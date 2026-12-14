from pythautomata.base_types.sequence import Sequence
from .general_observation_table import GeneralObservationTable
from pymodelextractor.learners.learning_result import LearningResult
from .general_teacher import GeneralTeacher
import time
from pymodelextractor.utils.time_bound_utilities import timeout
from pymodelextractor.learners.observation_table_learners.translators.partial_dfa_translator \
    import PartialDFATranslator

lamda = Sequence()

no_log = 0
info_log = 1
debug_log = 2
trace_log = 3

class GeneralLStarLearner:
    def __init__(self, model_translator, max_states = -1, max_query_lenght = -1, max_time = -1):
        self._model_translator = model_translator
        self._max_states = max_states
        self._max_query_length = max_query_lenght
        self._max_time = max_time
        self._history = []

    def _build_observation_table(self):
        self._observation_table = GeneralObservationTable()
    
    def _initialize_observation_table(self):
        self._observation_table.exp = [lamda]
        self._add_to_red(lamda)
        for symbol in self._symbols:
            self._add_to_blue(Sequence((symbol,)))

    def _add_to_blue(self, sequence: Sequence | list[Sequence]) -> bool:
        if isinstance(sequence, list):
            sequences = sequence
        else:
            sequences = [sequence]

        sequences_to_add = [candidate for candidate in sequences if candidate not in self._observation_table.blue]
        if len(sequences_to_add) == 0:
            return False

        required_suffixes = self._observation_table.exp
        queries = [candidate + suffix for candidate in sequences_to_add for suffix in required_suffixes]
        results = self._teacher.batch_membership_query(queries)

        surpassed_max_query_len = False
        index = 0
        for candidate in sequences_to_add:
            row = list(results[index:index + len(required_suffixes)])
            index += len(required_suffixes)
            self._observation_table.blue[candidate] = None
            self._observation_table[candidate] = row
            surpassed_max_query_len = surpassed_max_query_len or self._surpassed_max_query_len(
                candidate, required_suffixes)

        return surpassed_max_query_len
            
    def _add_to_red(self, sequence: Sequence) -> bool:
        surpassed_len = False
        if sequence not in self._observation_table.red:
            redValue, surpassed_max_query_len = self._get_filled_row_for(sequence)
            self._observation_table[sequence] = redValue
            self._observation_table.add_to_red(sequence, redValue)

            if surpassed_max_query_len:
                surpassed_len = True
        return surpassed_len
    
    def _get_filled_row_for(self, sequence: Sequence):
        required_suffixes = self._observation_table.exp

        queries = [sequence + suffix for suffix in required_suffixes]
        
        results = self._teacher.batch_membership_query(queries)
        return list(results), self._surpassed_max_query_len(sequence, required_suffixes)

    def _surpassed_max_query_len(self, sequence, required_suffixes):
        return (self._max_query_length != -1) and \
            (max(len(suffix) for suffix in required_suffixes) + len(sequence) > self._max_query_length)
    
    def learn(self, teacher, observation_table: GeneralObservationTable = None,
               log_hierachy: int = 0) -> LearningResult:
        # call _learn which now returns (bound_or_None, LearningResult)
        if self._max_time == -1:
            bound, result = self._learn(teacher, observation_table, log_hierachy)
            # pass the bound through to the final LearningResult
            return self._learning_results_for(self._history, result.info['duration'], bound)

        try:
            with timeout(self._max_time):
                bound, result = self._learn(teacher, observation_table, log_hierachy) 
                return self._learning_results_for(self._history, result.info['duration'], bound)
        except TimeoutError:
            if log_hierachy >= 1:
                    print("Stopped by time bound, max time:", self._max_time)
            if type(self._model_translator) == PartialDFATranslator:
                last_model = self._model_translator.translate(self._observation_table, 
                                                                    self._teacher.alphabet, 
                                                                    self._teacher.output_alphabet)
                self._history.append(last_model)
            # explicit bound string for timeout
            return self._learning_results_for(self._history, self._max_time, 'max_time')

    def _learn(self, teacher: GeneralTeacher, observation_table: GeneralObservationTable = None,
                log_hierachy: int = 0) -> tuple[str | None, LearningResult]:
        start_time = time.time()
        self.log_hierachy = log_hierachy
        if self.log_hierachy > no_log:
            print("**** Started lstar learning ****")
        self._teacher = teacher
        self._symbols = sorted(self._teacher.alphabet.symbols, key=lambda s: str(s))
        if observation_table is None:
            self._build_observation_table()
            self._initialize_observation_table()
        else:
            self._observation_table = observation_table
            self._observation_table.fill_observations(teacher)
        
        model = None
        answer = False
        counter = 1
        counterexample_counter = 0

        while not answer:
            start_iteration_time = time.time()
            if self.log_hierachy >= debug_log:
                print(" # Starting iteration " + str(counter))
            # _close now returns either None or 'max_query_length'
            bound = self._close()
            
            if bound:
                if type(self._model_translator) == PartialDFATranslator:
                    last_model = self._model_translator.translate(self._observation_table,
                                                                    self._teacher.alphabet,
                                                                    self._teacher.output_alphabet)
                    self._history.append(last_model)
                return bound, self._learning_results_for(self._history, time.time() - start_time, bound)

            bound = self._make_consistent()
            
            if bound:
                if type(self._model_translator) == PartialDFATranslator:
                    last_model = self._model_translator.translate(self._observation_table,
                                                                    self._teacher.alphabet,
                                                                    self._teacher.output_alphabet)
                    self._history.append(last_model)
                return bound, self._learning_results_for(self._history, time.time() - start_time, bound)

            # Check if the number of distinct red rows exceeds max_states
            if (self._max_states != -1) and (len(self._observation_table.redValues) > self._max_states):
                if self.log_hierachy >= info_log:
                    print("Stopped by max states bound, max states:", self._max_states, "red rows:", len(self._observation_table.redValues))
                return 'max_states', self._learning_results_for(self._history, time.time() - start_time, 'max_states')

            self._model_translator._output_alphabet = self._teacher.output_alphabet
            model = self._model_translator.translate(
                self._observation_table, self._teacher.alphabet, self._teacher.output_alphabet)
            self._history.append(model)

            start_eq_time = time.time()
            answer, counterexample = self._teacher.equivalence_query(model)
            eq_duration = time.time() - start_eq_time

            if not answer:
                if self.log_hierachy >= debug_log:
                    print("    - Found counterexample in " + str(eq_duration) + "s -> " + str(counterexample))
                counterexample_counter += 1

                bound = self._update_observation_table_with(counterexample)
                if bound:
                    if type(self._model_translator) == PartialDFATranslator:
                        last_model = self._model_translator.translate(self._observation_table,
                                                                        self._teacher.alphabet,
                                                                        self._teacher.output_alphabet)
                        self._history.append(last_model)
                    return bound, self._learning_results_for(self._history, time.time() - start_time, bound)
                
            else:
                if self.log_hierachy >= debug_log:
                    print("    - Made equivalence query in " + str(eq_duration) + "s")

            duration = time.time() - start_iteration_time
            if self.log_hierachy >= debug_log:
                print("  # Iteration " + str(counter) + " ended, duration: " + str(duration) + "s")
            counter += 1

        result = self._learning_results_for(self._history, time.time() - start_time)
        duration = time.time() - start_time
        if self.log_hierachy > no_log:
            print("**** Learning finished in " + str(duration) + "s using " + str(counterexample_counter) \
                + " counterexamples & final model ended with " + str(result.state_count) + " states ****" + '\n')

        # no stopping bound -> None
        return None, result

    def _update_observation_table_with(self, counterexample) -> (str | None):
        prefixes = counterexample.get_prefixes()
        for sequence in prefixes:
            if self._add_to_red(sequence):
                return 'max_query_length'
            
            for symbol in self._symbols:
                suffixedSequence = sequence + symbol
                if suffixedSequence not in prefixes:
                    if self._add_to_blue(suffixedSequence):
                        return 'max_query_length'
        
        return None
    
    def _learning_results_for(self, history, duration, bound:str=None):
        last_model = history[-1] if len(history) > 0 else None
        number_of_states = len(last_model.states) if last_model is not None else 0
        info = {
            'equivalence_queries_count': self._teacher.equivalence_queries_count,
            'equivalence_teacher_calls_count': self._teacher.equivalence_teacher_calls_count,
            'membership_queries_count': self._teacher.membership_queries_count,
            'observation_table': self._observation_table,
            'duration': duration,
            'history': history,
            'stopped_by_bound': bound,
        }
        return LearningResult(last_model, number_of_states, info)

    def _close(self):
        start_closing_time = time.time()
        closed_sequences = []
        while True:
            closed_counter_example = self._observation_table.is_closed()
            if closed_counter_example == None:
                if len(closed_sequences) > 0:
                    surpassed_max_query_len = self._add_suffixes_to_blue(closed_sequences)

                    if surpassed_max_query_len:
                        # return a bound string instead of a bare True
                        return 'max_query_length'
                    closed_sequences.clear()
                    continue

                duration = time.time() - start_closing_time
                if self.log_hierachy >= trace_log:
                    print("    . Closed table in " + str(duration) + "s")
                return None
            self._observation_table.move_from_blue_to_red(closed_counter_example)
            closed_sequences.append(closed_counter_example)
    

    def _add_suffixes_to_blue(self, sequences: Sequence | list[Sequence]) -> bool:
        if not isinstance(sequences, list):
            sequences = [sequences]

        suffixes = list(dict.fromkeys(sequence + symbol for sequence in sequences for symbol in self._symbols))
        return self._add_to_blue(suffixes)

    def _make_consistent(self):
        while True:
            start_consistent_time = time.time()
            inconsistency = self._observation_table.find_inconsistency(self._teacher.alphabet)
            duration = time.time() - start_consistent_time
            if self.log_hierachy >= trace_log:
                print("    + Found Inconsistency in " + str(duration) + "s")
            if inconsistency == None:
                return None
            
            start_consistent_time = time.time()
            # _resolve_inconsistency still returns bool; translate to bound
            if self._resolve_inconsistency(inconsistency):
                return 'max_query_length'

            duration = time.time() - start_consistent_time
            if self.log_hierachy >= trace_log:
                print("    + Resolved Inconsistency in " + str(duration) + "s")
            
            bound = self._close()

            if bound:
                return bound
    
    def _resolve_inconsistency(self, inconsistency):
        symbol = inconsistency.symbol + inconsistency.differenceSequence
        surpassed_max_query_len = False

        self._observation_table.exp.append(symbol)

        sequences = list(self._observation_table.observations)
        queries = [sequence + symbol for sequence in sequences]
        results = self._teacher.batch_membership_query(queries)

        for sequence, result in zip(sequences, results):
            self._observation_table[sequence].append(result)
            if self._surpassed_max_query_len(sequence, [symbol]):
                surpassed_max_query_len = True

        self._observation_table.update_red_values()
        return surpassed_max_query_len

    def _fill_hole_for(self, sequence: Sequence, suffix: Sequence):
        self._observation_table[sequence].append(
            self._teacher.membership_query(sequence + suffix))
        
        return self._surpassed_max_query_len(sequence, [suffix])