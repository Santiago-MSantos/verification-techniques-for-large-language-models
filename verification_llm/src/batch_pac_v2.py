from typing import Union
from pythautomata.base_types.alphabet import Alphabet
from pythautomata.base_types.sequence import Sequence
from pythautomata.abstract.model import Model
from pythautomata.abstract.boolean_model import BooleanModel
from pythautomata.utilities.sequence_generator import SequenceGenerator
from math import ceil, log, comb


class BatchPAC:
    """
    PAC learning comparison strategy with batch processing optimization.
    
    Processes all equivalence query samples in batch instead of individual queries,
    significantly improving performance when used with batch-capable models.
    
    V2 optimizations:
    - Generates all sequences upfront and sorts by length for deterministic behavior
    - Processes in chunks to avoid GPU memory saturation
    - Uses log-gamma for numerical stability in epsilon_star calculation
    - Supports adaptive chunking to align with model's batch_size
    
    Parameters:
    - chunk_size: Fixed chunk size (default 500) when adaptive_chunking=False
    - adaptive_chunking: If True, automatically sets chunk_size based on model's batch_size
    """
    
    def __init__(self, target_model_alphabet: Alphabet, epsilon: float, 
                delta: float, max_seq_length: int = 128, 
                compute_epsilon_star: bool = True, sequence_generator: SequenceGenerator = None,
                chunk_size: int = 500, adaptive_chunking: bool = False):
        self._epsilon = epsilon
        self._delta = delta
        self._equivalence_queries_count = 0
        self._equivalence_teacher_calls_count = 0
        self._compute_epsilon_star = compute_epsilon_star
        
        self._sequence_generator = sequence_generator
        self._chunk_size = chunk_size  # Fixed chunk size (default 500)
        self._adaptive_chunking = adaptive_chunking  # Enable adaptive chunking

    @property
    def equivalence_teacher_calls_count(self) -> int:
        return self._equivalence_teacher_calls_count

    def get_counterexample_between(self, model: Union[Model, BooleanModel], 
                               target_model: Union[Model, BooleanModel]) -> Sequence:
        self._equivalence_queries_count += 1
        total_sample_size = self._calculate_sample_size()
        
        # Generate ALL sequences at once and sort by length (deterministic behavior)
        all_sequences = self._sequence_generator.generate_words(total_sample_size)
        all_sequences.sort(key=len)  # Shortest first for optimal counterexample discovery
        
        # Determine chunk size based on adaptive_chunking setting
        if self._adaptive_chunking:
            # Adaptive: align chunk_size with model's batch_size
            model_batch_size = getattr(target_model, '_batch_size', None)
            if model_batch_size is None:
                model_batch_size = getattr(target_model, 'batch_size', 32)
            
            # Use a larger chunk aligned to the model batch size for efficient GPU utilization
            chunk_size = min(max(model_batch_size * 10, model_batch_size), total_sample_size)
        else:
            # Fixed chunk size (default 500)
            chunk_size = self._chunk_size
        
        error_count = 0
        counterexample = None
        
        for i in range(0, len(all_sequences), chunk_size):
            chunk = all_sequences[i:i + chunk_size]
            
            # Query target_model (GPT) in batch
            target_results = target_model.process_query_batch(chunk)
            self._equivalence_teacher_calls_count += 1
            
            for sequence, target_result in zip(chunk, target_results):
                model_result = model.process_query(sequence)
                if target_result != model_result:
                    if not self._compute_epsilon_star:
                        return sequence
                    error_count += 1
                    if counterexample is None or len(sequence) < len(counterexample):
                        counterexample = sequence
            
            # Explicit cleanup after each chunk
            del chunk
            del target_results
        
        # Cleanup full sequence list
        del all_sequences
    
        if error_count > 0:
            self._calculate_epsilon_star_with(error_count, total_sample_size)
        return counterexample

    def reset_statistics(self):
        self._equivalence_queries_count = 0
        self._equivalence_teacher_calls_count = 0
    
    def _calculate_sample_size(self):
        numberOfCalls = self._equivalence_queries_count
        sample_size = ceil((log(2) * (numberOfCalls + 1) - log(self._delta)) / self._epsilon)
        self.last_sample_size = sample_size
        return sample_size

    def _calculate_epsilon_star_with(self, error_count: int, total_sample_size: int):
        # Use log-gamma to avoid overflow with large combinatorial numbers
        import math
        n = total_sample_size
        k = error_count
        log_combinations = math.lgamma(n + 1) - (math.lgamma(k + 1) + math.lgamma(n - k + 1))
        
        if (n - k) == 0:
            self.epsilon_star = float('inf')
        else:
            self.epsilon_star = (log_combinations - math.log(self._delta)) / (n - k)