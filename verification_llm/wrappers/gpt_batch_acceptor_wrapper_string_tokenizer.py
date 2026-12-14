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
        batch_size=32,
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
            torch.Tensor: validity per sequence
        """
        B, T = input_ids.shape

        with torch.no_grad():
            logits = self.model(input_ids, attention_mask=attention_mask).logits      # [B, T, V]

        # --- 1. Top-K Check ---
        shift_logits = logits[:, :-1, :]          # [B, T-1, V]
        shift_labels = input_ids[:, 1:]           # [B, T-1]
        real_positions = (attention_mask[:, 1:] == 1)

        # Initialize validity
        valid = torch.ones(B, dtype=torch.bool, device=self.device)

        # Optional Top-K check
        if top_k is not None and top_k > 0:
            topk_values, _ = torch.topk(shift_logits, top_k, dim=-1)
            cutoff = topk_values[..., -1].unsqueeze(-1)     # [B, T-1, 1]

            target_logits = torch.gather(
                shift_logits, dim=-1, index=shift_labels.unsqueeze(-1)
            )  # [B, T-1, 1]

            too_low = (target_logits < cutoff).squeeze(-1)
            valid = valid & ~(too_low & real_positions).any(dim=1)
            
            del topk_values, cutoff, target_logits, too_low # Liberar RAM

        # --- 2. EOS Check ---
        # Buscamos la posición del último token real antes del padding
        seq_lengths = attention_mask.sum(dim=1)
        last_real_pos = seq_lengths - 1   # position of last real token (0-based)

        # Extraer logits solo de la última posición
        last_logits = logits[torch.arange(B, device=self.device), last_real_pos]  # [B, V]

        if top_k is not None and top_k > 0:
            _, top_indices = torch.topk(last_logits, top_k, dim=-1)
            eos_id = self.tokenizer.eos_token_id
            eos_allowed = (top_indices == eos_id).any(dim=-1)
            valid = valid & eos_allowed

        del logits # ELIMINAR el objeto más pesado de la GPU
        return valid

    def process_query(self, sequence: Sequence):
        return self.process_query_batch([sequence])[0]

    def process_query_batch(self, sequences: list[Sequence]):
        """Process a batch of query sequences."""
        if not sequences: return []
    
        all_valid = []
        
        # NO procesamos todo el guide al principio, lo hacemos por bloques
        for i in range(0, len(sequences), self._batch_size):
            batch = sequences[i:i + self._batch_size]
            
            # 1. Filtrar con el guide solo para este mini-batch
            guide_results = [self.guide.process_query(seq) for seq in batch]
            valid_indices = [j for j, passed in enumerate(guide_results) if passed]
            
            # Resultado por defecto: False
            batch_results = torch.zeros(len(batch), dtype=torch.bool, device=self.device)
            
            if valid_indices:
                valid_sequences = [batch[j] for j in valid_indices]
                
                # 2. Tokenizar y consultar GPT
                tokenized = self.tokenize_batch(valid_sequences)
                
                # Liberamos memoria de la secuencia original antes de la inferencia pesada
                valid_tensor = self.check_sequences(
                    tokenized["input_ids"],
                    tokenized["attention_mask"],
                    top_k=self._topk
                )
                
                # 3. Asignar resultados
                batch_results[valid_indices] = valid_tensor
                
                # Limpiar tensores de GPU inmediatamente
                del tokenized
                del valid_tensor
            
            # Pasar a CPU y limpiar VRAM
            all_valid.extend(batch_results.cpu().tolist())
            del batch_results
            
            # Opcional: forzar limpieza de caché si la GPU es pequeña
            # torch.cuda.empty_cache()
            
        return all_valid
