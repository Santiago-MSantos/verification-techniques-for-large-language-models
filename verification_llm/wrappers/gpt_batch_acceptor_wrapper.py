from pythautomata.base_types.symbol import SymbolStr, Symbol
from pythautomata.base_types.sequence import Sequence
from pythautomata.base_types.alphabet import Alphabet
import torch

class GPTBatchAcceptorWrapper:
    """GPT acceptor wrapper with batch processing for efficient query handling. 
    Uses manual tokenization of individual symbols, then concatenates token IDs. 
    Implements custom batch construction with padding and attention masks."""
    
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
        batch_size=32,
    ):
        self.guide = guide
        self.model = model
        self.device = device
        self.tokenizer = tokenizer
        self.device = device
        self._alphabet = alphabet
        self._prompt = prompt
        self._topk = topk
        self._check_is_defined = check_is_defined
        self._debug = debug
        self._batch_size = batch_size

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

    def process_query(self, sequence: Sequence):
        return self.process_query_batch([sequence])[0]

    def process_query_batch(self, sequences: list[Sequence]):
        assert isinstance(sequences, list), "Input must be a list of sequences"

        if not sequences:
            return []

        # Pre-allocate result list
        all_valid = []
        
        # Check guide for all sequences first
        guide_results = [self.guide.process_query(seq) for seq in sequences]
        
        for i in range(0, len(sequences), self._batch_size):
            batch = sequences[i:i + self._batch_size]
            batch_size = len(batch)
            guide_batch = guide_results[i:i + batch_size]
            
            # Filter sequences that passed the guide check
            valid_indices = [j for j, passed in enumerate(guide_batch) if passed]
            
            batch_results = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
            
            if valid_indices:
                valid_sequences = [batch[j] for j in valid_indices]
                
                # Process valid sequences in sub-batches to avoid OOM
                for sub_i in range(0, len(valid_sequences), self._batch_size):
                    sub_batch = valid_sequences[sub_i:sub_i + self._batch_size]
                    sub_indices = valid_indices[sub_i:sub_i + len(sub_batch)]
                    
                    # Tokenize sub-batch
                    tokenized = self.tokenize_batch(sub_batch)
                    
                    # Check sequences
                    valid_tensor = self.check_sequences(
                        tokenized["input_ids"],
                        tokenized["attention_mask"],
                        top_k=self._topk
                    )
                    
                    # Map results back
                    batch_results[sub_indices] = valid_tensor
            
            # Transfer batch results to CPU immediately to avoid OOM
            all_valid.extend(batch_results.cpu().tolist())
        
        return all_valid

    
    def sequence_to_string_list(self, seq: Sequence) -> list[str]:
        return [str(sym) for sym in seq]
    
    def with_prompt(self, symbols: list[str]) -> list[str]:
        if self._prompt is None:
            return symbols
        return [self._prompt] + symbols
    
    # We manually tokenize batches and build the attention mask. 
    # This is because the default way the tokenizes work is not valid in this approach
    def tokenize_batch(self, sequences: list[Sequence]):
        sequences_len = []
        sequences_ids = []

        for seq in sequences:
            prompted_seq = self.with_prompt(self.sequence_to_string_list(seq))
            tokenized_seq = [
                tok
                for x in prompted_seq
                for tok in self.tokenizer.tokenize(x)
            ]
            sequence_ids = self.tokenizer.convert_tokens_to_ids(tokenized_seq)

            # Handle empty-after-prompt case
            if len(sequence_ids) == 0:
                if self.tokenizer.bos_token_id is not None:
                    sequence_ids = [self.tokenizer.bos_token_id]
                else:
                    sequence_ids = [self.tokenizer.eos_token_id]

            sequences_ids.append(sequence_ids)
            sequences_len.append(len(sequence_ids))

        
        max_len = max(sequences_len)

        input_ids = []
        attention_mask = []

        for seq in sequences_ids:
            padding_length = max_len - len(seq)
            input_ids.append(seq + [self.tokenizer.pad_token_id] * padding_length)
            attention_mask.append([1] * len(seq) + [0] * padding_length)

        # Single tensor creation directly on GPU (avoid CPU → GPU transfer)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long, device=self.device),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=self.device),
        }
    
    def check_sequences(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,     # strongly recommended
            top_k: int | None = None,
    ) -> torch.Tensor:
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
        B, _ = input_ids.shape
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device) if attention_mask is not None else None

        with torch.no_grad():
            logits = self.model(input_ids, attention_mask=attention_mask).logits      # [B, T, V]

        shift_logits = logits[:, :-1, :]          # [B, T-1, V]
        shift_labels = input_ids[:, 1:]           # [B, T-1]

        # ── Determine real positions ─────────────────────────────────────────────
        if attention_mask is not None:
            real_positions = attention_mask[:, 1:] == 1      # [B, T-1]
        else:
            real_positions = (shift_labels != pad_token_id)  # fallback

        # ── Initialize validity ──────────────────────────────────────────────────
        valid = torch.ones(B, dtype=torch.bool, device=self.device)

        # ── 1. Optional Top-K check ──────────────────────────────────────────────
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

        # ── 3. EOS check after last real token ───────────────────────────────────
        seq_lengths = attention_mask.sum(dim=1) if attention_mask is not None else \
                    (input_ids != pad_token_id).sum(dim=1)

        last_real_pos = seq_lengths - 1   # position of last real token (0-based)

        # Gather last real logits
        last_logits = logits[torch.arange(B, device=self.device), last_real_pos]  # [B, V]

        # EOS must be allowed by model (top-k) and by DFA
        eos_allowed = torch.full((B,), True, dtype=torch.bool, device=self.device)

        if top_k is not None and top_k > 0:
            _, top_indices = torch.topk(last_logits, top_k, dim=-1)
            eos_allowed = eos_allowed & (top_indices == self.tokenizer.eos_token_id).any(dim=-1)

        valid = valid & eos_allowed

        return valid
