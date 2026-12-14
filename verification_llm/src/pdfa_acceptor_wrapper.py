from pythautomata.abstract.probabilistic_model import ProbabilisticModel
from pythautomata.base_types.symbol import SymbolStr, Symbol
from pythautomata.base_types.sequence import Sequence
from pythautomata.base_types.alphabet import Alphabet
from collections import OrderedDict

class PDFAAcceptorWrapper():
    def __init__(self, model, alphabet:Alphabet):
        self._model = model
        self._alphabet = alphabet

    @property
    def name(self) -> str:
        return self.model.name
    
    @property
    def terminal_symbol(self) -> Symbol:
        return self.model.terminal_symbol

    @property
    def alphabet(self) -> Alphabet:
        return self._alphabet

    @property
    def output_alphabet(self) -> Alphabet:
        return [True, False]

    def accepts(self, sequence: Sequence) -> bool:
        actual_state = self._model.get_first_state()
        for symbol in sequence.value:
            transitions = actual_state.transitions_list_for(symbol)
            next_state = transitions[0][0]  # Assumes deterministic transitions (1 per symbol)
            weight = transitions[0][1]
            if weight <= 0: return False
            actual_state = next_state

        if actual_state.final_weight > 0: return True

        return False

    def process_query(self, sequence: Sequence):
        return self.accepts(sequence)