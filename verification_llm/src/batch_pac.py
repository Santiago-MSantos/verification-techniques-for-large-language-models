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
    """
    
    def __init__(self, target_model_alphabet: Alphabet, epsilon: float, 
                delta: float, max_seq_length: int = 128, 
                compute_epsilon_star: bool = True, sequence_generator: SequenceGenerator = None):
        self._epsilon = epsilon
        self._delta = delta
        self._equivalence_queries_count = 0
        self._equivalence_teacher_calls_count = 0
        self._compute_epsilon_star = compute_epsilon_star
        
        self._sequence_generator = sequence_generator

    @property
    def equivalence_teacher_calls_count(self) -> int:
        return self._equivalence_teacher_calls_count

    def get_counterexample_between(self, model: Union[Model, BooleanModel], 
                                   target_model: Union[Model, BooleanModel]) -> Sequence:
        self._equivalence_queries_count += 1
        sample_size = self._calculate_sample_size()
        sequences = self._sequence_generator.generate_words(sample_size)
        sequences.sort(key=len)
        
        # Batch process target_model (batch-capable)
        target_results = target_model.process_query_batch(sequences)
        self._equivalence_teacher_calls_count += 1
        
        error_count = 0
        counterexample = None
        
        # Process model (hypothesis) one by one (not batch-capable)
        for sequence, target_result in zip(sequences, target_results):
            model_result = model.process_query(sequence)
            if target_result != model_result:
                print("Found counterexample: " + str(sequence), 
                      "Hypothesis:", target_result, 
                      "Model:", model_result)
                if not self._compute_epsilon_star:
                    return sequence
                error_count += 1
                if counterexample is None or len(sequence) < len(counterexample):
                    counterexample = sequence
        
        if error_count > 0:
            self._calculate_epsilon_star_with(error_count)
        return counterexample

    def reset_statistics(self):
        self._equivalence_queries_count = 0
        self._equivalence_teacher_calls_count = 0
    
    def _calculate_sample_size(self):
        numberOfCalls = self._equivalence_queries_count
        sample_size = ceil((log(2) * (numberOfCalls + 1) - log(self._delta)) / self._epsilon)
        self.last_sample_size = sample_size
        return sample_size

    def _calculate_epsilon_star_with(self, errorCount: int):
        combinations = comb(self.last_sample_size, errorCount)
        if (self.last_sample_size - errorCount) == 0:
            self.epsilon_star = float('inf')
        else:
            self.epsilon_star = (log(combinations) - log(self._delta)) \
                 / (self.last_sample_size - errorCount)
