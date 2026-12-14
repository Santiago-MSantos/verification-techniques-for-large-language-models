from pythautomata.base_types.symbol import SymbolStr, Symbol
from pythautomata.base_types.sequence import Sequence
from pythautomata.base_types.alphabet import Alphabet
import torch

class GPTBatchAcceptorWrapperStringTokenizer:
    """GPT acceptor wrapper using string-based tokenization with batch processing. Concatenates symbols into strings first, then uses the tokenizer's native batch encoding. This approach respects word boundaries and subword tokenization patterns."""
    
    def __init__(
        self,
        guide,
        alphabet: Alphabet,
        device: str,
        model,
        tokenizer,
        prompt: str,
        topk=None,
        check_is_defined=True,
        debug=False,
    ):
        self.guide = guide
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        self._alphabet = alphabet
        self._prompt = prompt
        self._topk = topk
        self._check_is_defined = check_is_defined
        self._debug = debug

    @property
    def name(self) -> str:
        return "GPT_2"

    @property
    def terminal_symbol(self) -> Symbol:
        return SymbolStr(self.tokenizer.eos_token)

    @property
    def alphabet(self) -> Alphabet:
        return self._alphabet

    @property
    def output_alphabet(self) -> Alphabet:
        return [True, False]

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
        Tokenize a batch of sequences using the tokenizer's standard batch encoding.
        Converts each sequence to a string and uses the tokenizer normally.
        """
        # Convert sequences to strings with optional prompt
        texts = [self.with_prompt(self.sequence_to_string(seq)) for seq in sequences]
        
        # Handle empty strings - ensure at least BOS token
        # This is needed when an empty sequence has no prompt
        processed_texts = []
        for text in texts:
            if not text or text.strip() == "":
                # For empty text, use just the BOS token if available, otherwise EOS
                if self.tokenizer.bos_token:
                    processed_texts.append(self.tokenizer.bos_token)
                else:
                    processed_texts.append(self.tokenizer.eos_token)
            else:
                processed_texts.append(text)
        
        # Use tokenizer's batch encoding
        encoded = self.tokenizer(
            processed_texts,
            padding=True,
            return_tensors="pt",
            add_special_tokens=True
        )
        
        return {
            "input_ids": encoded["input_ids"].to(self.device),
            "attention_mask": encoded["attention_mask"].to(self.device),
        }

    def check_sequences(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            top_k: int | None = None,
    ) -> list[bool]:
        """
        Check if sequences are valid according to:
        - Optional top-k sampling constraint
        - EOS must be allowed after last real token

        Args:
            input_ids: Tensor [B, T]
            attention_mask: Tensor [B, T]
            top_k: int | None
        Returns:
            list[bool]: validity per sequence
        """
        B, T = input_ids.shape
        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device) if attention_mask is not None else None

        with torch.no_grad():
            logits = self.model(input_ids, attention_mask=attention_mask).logits      # [B, T, V]

        shift_logits = logits[:, :-1, :]          # [B, T-1, V]
        shift_labels = input_ids[:, 1:]           # [B, T-1]

        # Determine real positions
        if attention_mask is not None:
            real_positions = attention_mask[:, 1:] == 1      # [B, T-1]
        else:
            real_positions = (shift_labels != self.tokenizer.pad_token_id)

        # Initialize validity
        valid = torch.ones(B, dtype=torch.bool, device=device)

        # Optional Top-K check
        if top_k is not None and top_k > 0:
            topk_values, _ = torch.topk(shift_logits, top_k, dim=-1)
            cutoff = topk_values[..., -1].unsqueeze(-1)     # [B, T-1, 1]

            target_logits = torch.gather(
                shift_logits, dim=-1, index=shift_labels.unsqueeze(-1)
            )  # [B, T-1, 1]

            too_low = target_logits < cutoff
            real_too_low = too_low.squeeze(-1) & real_positions

            any_real_masked = real_too_low.any(dim=1)
            valid = valid & ~any_real_masked

        # EOS check after last real token
        seq_lengths = attention_mask.sum(dim=1) if attention_mask is not None else \
                    (input_ids != self.tokenizer.pad_token_id).sum(dim=1)

        last_real_pos = seq_lengths - 1   # position of last real token (0-based)

        # Gather last real logits
        last_logits = logits[torch.arange(B, device=device), last_real_pos]  # [B, V]

        # EOS must be allowed by model (top-k)
        eos_allowed = torch.full((B,), True, dtype=torch.bool, device=device)

        if top_k is not None and top_k > 0:
            _, top_indices = torch.topk(last_logits, top_k, dim=-1)
            eos_allowed = eos_allowed & (top_indices == self.tokenizer.eos_token_id).any(dim=-1)

        valid = valid & eos_allowed

        return valid.cpu().tolist()

    def _get_probability(self, sequence):
        """Get probability for a single sequence."""
        text = self.with_prompt(self.sequence_to_string(sequence))
        
        # Tokenize
        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=True
        )
        input_ids = encoded["input_ids"].to(self.device)

        with torch.inference_mode():
            output = self.model(input_ids)
            logits = output.logits  # shape: (1, T, vocab)

            # Optimized check (Vectorized)
            if self._check_is_defined:
                shift_logits = logits[:, :-1, :]  # Shape: (1, T-1, Vocab)
                shift_labels = input_ids[:, 1:]  # Shape: (1, T-1)

                if self._topk and self._topk > 0:
                    topk_values, _ = torch.topk(shift_logits, self._topk, dim=-1)  # (1, T-1, k)
                    cutoff_values = topk_values[:, :, -1].unsqueeze(-1)  # (1, T-1, 1)

                    target_logits = torch.gather(shift_logits, -1, shift_labels.unsqueeze(-1))  # (1, T-1, 1)

                    invalid_mask = target_logits < cutoff_values

                    if invalid_mask.any():
                        if self._debug:
                            print(f"\n❌ Undefined sequence detected via vector check.")
                        return False

            # Final Probability Calculation
            last_token_logits = logits[:, -1, :]

            # Apply Top-K to last token
            if self._topk is not None and self._topk > 0:
                topk_values, topk_indices = torch.topk(last_token_logits, self._topk, dim=-1)
                mask = torch.full_like(last_token_logits, float("-inf"))
                mask.scatter_(1, topk_indices, topk_values)
                last_token_logits = mask

            probs = torch.softmax(last_token_logits, dim=-1)[0]
            eos_prob = probs[self.tokenizer.eos_token_id].item()
            return eos_prob > 0

    def process_query(self, sequence: Sequence):
        """Process a single query sequence."""
        if self.guide.process_query(sequence) == False:
            return False

        return self._get_probability(sequence)

    def process_query_batch(self, sequences: list[Sequence]):
        """Process a batch of query sequences."""
        assert isinstance(sequences, list), "Input must be a list of sequences"

        if not sequences:
            return []

        dfa_accepts = [self.guide.process_query(seq) for seq in sequences]

        batch = self.tokenize_batch(sequences)
        model_accepts = self.check_sequences(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            top_k=self._topk,
        )

        return [
            dfa_acc and model_acc
            for dfa_acc, model_acc in zip(dfa_accepts, model_accepts)
        ]
