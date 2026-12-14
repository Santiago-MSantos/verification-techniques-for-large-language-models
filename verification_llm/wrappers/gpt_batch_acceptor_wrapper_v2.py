from pythautomata.base_types.symbol import SymbolStr, Symbol
from pythautomata.base_types.sequence import Sequence
from pythautomata.base_types.alphabet import Alphabet
import torch

class GPTBatchAcceptorWrapper:
    """GPT acceptor wrapper with batch processing for efficient query handling. Uses manual tokenization of individual symbols, then concatenates token IDs. Implements custom batch construction with padding and attention masks."""
    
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
    
    def check_sequences(self, input_ids, attention_mask, top_k=None) -> torch.Tensor:
        B, T = input_ids.shape
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
    
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask=attention_mask).logits # [B, T, V]
    
        # --- 1. Top-K Check ---
        # Trabajamos con los logits desplazados
        shift_logits = logits[:, :-1, :] 
        shift_labels = input_ids[:, 1:]
        real_positions = (attention_mask[:, 1:] == 1)
    
        valid = torch.ones(B, dtype=torch.bool, device=self.device)
    
        if top_k is not None and top_k > 0:
            topk_values, _ = torch.topk(shift_logits, top_k, dim=-1)
            cutoff = topk_values[..., -1].unsqueeze(-1)
            target_logits = torch.gather(shift_logits, dim=-1, index=shift_labels.unsqueeze(-1))
            
            too_low = (target_logits < cutoff).squeeze(-1)
            valid = valid & ~(too_low & real_positions).any(dim=1)
            
            del topk_values, cutoff, target_logits, too_low # Liberar RAM
    
        # --- 2. EOS Check ---
        # Buscamos la posición del último token real antes del padding
        seq_lengths = attention_mask.sum(dim=1)
        last_real_pos = seq_lengths - 1
        
        # Extraer logits solo de la última posición
        last_logits = logits[torch.arange(B, device=self.device), last_real_pos]
        
        if top_k is not None and top_k > 0:
            _, top_indices = torch.topk(last_logits, top_k, dim=-1)
            eos_id = self.tokenizer.eos_token_id
            eos_allowed = (top_indices == eos_id).any(dim=-1)
            valid = valid & eos_allowed
    
        del logits # ELIMINAR el objeto más pesado de la GPU
        return valid