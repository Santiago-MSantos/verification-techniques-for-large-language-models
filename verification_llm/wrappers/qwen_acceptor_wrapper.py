from pythautomata.base_types.symbol import SymbolStr, Symbol
from pythautomata.base_types.sequence import Sequence
from pythautomata.base_types.alphabet import Alphabet
import torch

class QwenAcceptorWrapper:
    """Qwen acceptor wrapper using string-based tokenization with batch processing. 
    Concatenates symbols into strings first, then uses the tokenizer's native batch encoding. 
    This approach respects word boundaries and subword tokenization patterns."""
    
    def __init__(
        self,
        guide,
        alphabet: Alphabet,
        model,
        tokenizer,
        prompt: str,
        topk=None,
        topp=None,
        temperature=None,
        check_is_defined=True,
        debug=False,
        batch_size=32,
        check_eos: bool = True,
    ):
        self.guide = guide
        self.model = model
        self.tokenizer = tokenizer
        self._alphabet = alphabet
        self._prompt = prompt
        self._topk = topk
        self._topp = topp
        self._temperature = temperature if temperature is not None else 1.0
        self._check_is_defined = check_is_defined
        self._debug = debug
        self._batch_size = batch_size
        self._chat_prefix_input_ids = self._build_chat_prefix_input_ids()
        self._chat_prefix_len = self._chat_prefix_input_ids.shape[0]
        self._check_eos = check_eos

    def _build_chat_prefix_input_ids(self) -> torch.Tensor:
        """Pre-tokenize the static chat template + prompt once."""
        prompt_content = self._prompt if self._prompt is not None else ""

        prefix_input_ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_content}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        )

        if isinstance(prefix_input_ids, torch.Tensor):
            return prefix_input_ids.squeeze(0).to(dtype=torch.long)

        return torch.tensor(prefix_input_ids, dtype=torch.long)

    @property
    def name(self) -> str:
        return "Qwen"

    @property
    def terminal_symbol(self) -> Symbol:
        return SymbolStr(self.tokenizer.eos_token)

    @property
    def alphabet(self) -> Alphabet:
        return self._alphabet

    @property
    def output_alphabet(self) -> Alphabet:
        return [True, False]

    @property
    def device(self):
        """Get the device from the model."""
        return self.model.device

    def sequence_to_string(self, seq: Sequence) -> str:
        """Convert a sequence to a single string with no spaces between symbols."""
        return "".join(str(sym) for sym in seq)
    
    def with_prompt(self, text: str) -> str:
        """Prepend prompt to the text if prompt exists."""
        if self._prompt is None:
            return text
        return self._prompt + text
    
    def tokenize_batch(self, sequences: list[Sequence]):        
        """
        Build a left-padded batch from:
        - fixed chat prefix tokens (prompt/template)
        - per-sequence tokens (without special tokens)

        This guarantees we can track prompt-vs-sequence boundaries per sample and
        only validate the sequence portion later.
        """
        prefix_ids = self._chat_prefix_input_ids.tolist()

        # Batch-tokenize all sequence texts at once
        texts = [self.sequence_to_string(seq) for seq in sequences]
        encoded = self.tokenizer(texts, add_special_tokens=False)

        # Prepend the shared prefix to each tokenized sequence
        all_input_ids = [prefix_ids + ids for ids in encoded["input_ids"]]

        # Left-pad and build attention masks via the tokenizer's pad utility
        padded = self.tokenizer.pad(
            {"input_ids": all_input_ids},
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        return {
            "input_ids": padded["input_ids"],
            "attention_mask": padded["attention_mask"],
            "prefix_lengths": torch.full(
                (len(sequences),),
                len(prefix_ids),
                dtype=torch.long,
                device=self.device,
            ),
        }

    def _apply_sampling_filters(
            self,
            probs: torch.Tensor,
            top_k: int | None = None,
            top_p: float | None = None,
    ) -> torch.Tensor:
        """
        Apply top-k and/or top-p filtering to probability distributions.
        Returns a boolean mask indicating which tokens are allowed.

        Args:
            probs: Tensor [..., V] probability distributions
            top_k: Optional top-k threshold
            top_p: Optional top-p (nucleus) threshold

        Returns:
            torch.Tensor: Boolean mask [..., V] where True = token is allowed
        """
        original_shape = probs.shape
        vocab_size = original_shape[-1]
        
        # Start with all tokens allowed
        allowed = torch.ones_like(probs, dtype=torch.bool)

        # Apply top-k filter
        if top_k is not None and top_k > 0:
            k = min(top_k, vocab_size)
            topk_probs, topk_indices = torch.topk(probs, k, dim=-1)
            cutoff_k = topk_probs[..., -1:]  # [..., 1]
            allowed = allowed & (probs >= cutoff_k)

        # Apply top-p (nucleus) filter
        if top_p is not None and 0.0 < top_p < 1.0:
            # If top_k was applied, only work with those k candidates (already sorted from topk)
            if top_k is not None and top_k > 0:
                # Reuse topk results - already sorted in descending order
                sorted_probs = topk_probs
                sorted_indices = topk_indices
            else:
                sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
            
            # Compute cumulative probabilities
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
            
            # Create mask for nucleus (tokens to keep)
            nucleus_mask = cumsum_probs <= top_p
            nucleus_mask[..., 0] = True  # Always include top token
            
            # Map back to original token order
            topp_allowed = torch.zeros_like(probs, dtype=torch.bool)
            topp_allowed.scatter_(-1, sorted_indices, nucleus_mask)
            
            allowed = allowed & topp_allowed
            
            del sorted_probs, sorted_indices, cumsum_probs, nucleus_mask, topp_allowed

        return allowed

    def check_sequences(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            prefix_lengths: torch.Tensor,
            top_k: int | None = None,
            top_p: float | None = None,
            temperature: float = 1.0,
    ) -> torch.Tensor:
        """
        Check if sequences are valid according to:
        - Optional temperature scaling
        - Optional top-k sampling constraint
        - Optional top-p (nucleus) sampling constraint
        - EOS must be allowed after last real token

        Args:
            input_ids: Tensor [B, T]
            attention_mask: Tensor [B, T]
            prefix_lengths: Tensor [B] with the number of prefix tokens
            top_k: int | None
            top_p: float | None (nucleus sampling threshold)
            temperature: float (default 1.0, must be > 0)
        Returns:
            torch.Tensor: validity per sequence
        """
        B, T = input_ids.shape

        with torch.no_grad():
            logits = self.model(
                input_ids,
                attention_mask=attention_mask,
            ).logits  # [B, T, V]

        # Apply temperature scaling
        if temperature != 1.0:
            logits = logits / temperature

        # Convert logits to probabilities using softmax
        probs = torch.softmax(logits, dim=-1)  # [B, T, V]

        # Apply sampling filters to get allowed token masks
        allowed_tokens = self._apply_sampling_filters(probs, top_k=top_k, top_p=top_p)  # [B, T, V]

        # --- Token-level validation (except last position) ---
        shift_allowed = allowed_tokens[:, :-1, :]  # [B, T-1, V]
        shift_labels = input_ids[:, 1:]            # [B, T-1]
        real_positions = (attention_mask[:, 1:] == 1)
        seq_lengths = attention_mask.sum(dim=1)
        pad_lengths = T - seq_lengths

        # Determine which positions to check (sequence portion only)
        positions = torch.arange(shift_labels.shape[1], device=self.device).unsqueeze(0)
        start_positions = (pad_lengths + prefix_lengths - 1).clamp_min(0).unsqueeze(1)
        check_positions = positions >= start_positions

        # Check if actual tokens are allowed
        token_allowed = torch.gather(
            shift_allowed, dim=-1, index=shift_labels.unsqueeze(-1)
        ).squeeze(-1)  # [B, T-1]

        # Sequences are invalid if any checked token is not allowed
        token_invalid = (~token_allowed & real_positions & check_positions).any(dim=1)
        valid = ~token_invalid

        if self._check_eos:
            # --- EOS validation at last position ---
            token_positions = torch.arange(T, device=self.device).unsqueeze(0).expand(B, -1)
            last_real_pos = (token_positions * attention_mask.long()).max(dim=1).values

            # Check if EOS is allowed at last position
            eos_id = self.tokenizer.eos_token_id
            last_allowed = allowed_tokens[torch.arange(B, device=self.device), last_real_pos]  # [B, V]
            eos_allowed = last_allowed[:, eos_id]  # [B]

            valid = valid & eos_allowed

        del logits, probs, allowed_tokens
        return valid

    def process_query(self, sequence: Sequence):
        return self.process_query_batch([sequence])[0]

    def process_query_batch(self, sequences: list[Sequence]):
        """Process query sequences with optional guide pre-filtering and batched LM checks."""
        assert isinstance(sequences, list), "Input must be a list of sequences"

        if not sequences:
            return []

        all_valid = []
        if self.guide is not None:
            guide_results = [self.guide.process_query(seq) for seq in sequences]
        else:
            guide_results = [True] * len(sequences)

        for i in range(0, len(sequences), self._batch_size):
            batch = sequences[i:i + self._batch_size]
            batch_size = len(batch)
            guide_batch = guide_results[i:i + batch_size]

            valid_indices = [j for j, passed in enumerate(guide_batch) if passed]

            batch_results = torch.zeros(batch_size, dtype=torch.bool, device=self.device)

            if valid_indices:
                valid_sequences = [batch[j] for j in valid_indices]

                tokenized = self.tokenize_batch(valid_sequences)

                valid_tensor = self.check_sequences(
                    tokenized["input_ids"],
                    tokenized["attention_mask"],
                    tokenized["prefix_lengths"],
                    top_k=self._topk,
                    top_p=self._topp,
                    temperature=self._temperature
                )

                batch_results[valid_indices] = valid_tensor

                del tokenized
                del valid_tensor

            all_valid.extend(batch_results.cpu().tolist())
            del batch_results

        # print(f"Batch processing results (size: {len(sequences)}):")
        # for seq, result in zip(sequences, all_valid):
        #     entry = {
        #         'sequence': [str(sym) for sym in seq],
        #         'result': result
        #     }
        #     print(entry)

        return all_valid

