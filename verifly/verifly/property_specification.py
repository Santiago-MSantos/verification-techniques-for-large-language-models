from abc import ABC, abstractmethod
from typing import Any
from . import tlm


class PropertySpecification(ABC):
    """Abstract interface for property specifications used by on-the-fly checkers.

    Implementations must provide a `label_state(state)` method that returns
    one of the strings: "YES", "NO", or "UNKNOWN". The checker will use
    this labeling to drive exploration.
    """

    @abstractmethod
    def label_state(self, state: Any, **kwargs) -> str:
        raise NotImplementedError()


class AutomatonPropertySpecification(PropertySpecification):
    """A lightweight wrapper for automaton-based properties.

    The current checker interface only asks for a state label, so this
    implementation evaluates the automaton transition on the current model
    state and reports "YES" when the resulting automaton state is accepting.
    The transition hook is kept for compatibility with existing examples.
    """

    def __init__(self, automaton, initial_automaton_state, transition_fn):
        self.automaton = automaton
        self.initial_automaton_state = initial_automaton_state
        self.transition_fn = transition_fn
        self.property_type = "automaton"

    def label_state(self, state: Any, **kwargs) -> str:
        next_automaton_state = self.transition_fn(self.automaton, self.initial_automaton_state, state)
        if self._is_accepting(next_automaton_state):
            return "YES"
        return "UNKNOWN"

    def step_automaton(self, current_state, next_state):
        """Compatibility hook used by the checker during expansion."""
        return self.transition_fn(self.automaton, self.initial_automaton_state, next_state)

    def description(self):
        return "Automaton property specification"

    def _is_accepting(self, state) -> bool:
        if hasattr(self.automaton, "is_accepting"):
            return self.automaton.is_accepting(state)
        accepting_states = getattr(self.automaton, "accepting_states", None)
        if accepting_states is not None:
            return state in accepting_states
        return False


class TLMPropertySpecification(PropertySpecification):
    """A minimal wrapper that uses existing PCTL formula objects to label states.

    This wrapper evaluates state formulas (atomic propositions and Boolean
    combinations) using the provided interpreter's `lab_eval` method. It is
    intended to be passed to the unified on-the-fly checkers.
    """

    def __init__(self, interpreter, phi1, phi2=None):
        # For bounded-until style checks we keep both phi1 and phi2.
        # Accept both the explicit two-argument form and a single
        # BoundedUntil instance for compatibility with examples.
        self.interpreter = interpreter

        if phi2 is None and hasattr(phi1, "phi1") and hasattr(phi1, "phi2"):
            self.phi1 = phi1.phi1
            self.phi2 = phi1.phi2
            self.k = getattr(phi1, "k", None)
        else:
            self.phi1 = phi1 if phi2 is not None else tlm.TLM_TRUE()
            self.phi2 = phi2 if phi2 is not None else phi1
            self.k = getattr(self.phi2, "k", None)
        self.property_type = "pctl"

    def description(self):
        return "TLM property specification"

    def label_state(self, state: Any, **kwargs) -> str:
        # YES if phi2 holds
        if self._eval_state_formula(state, self.phi2):
            return "YES"
        # NO if phi1 does not hold
        if not self._eval_state_formula(state, self.phi1):
            return "NO"
        return "UNKNOWN"
    
    def _evaluate_path_formula(self, state: Any) -> str:
        """Evaluate a path formula from a state."""
        raise NotImplementedError()
    
    def _eval_state_formula(self, state: Any, formula) -> bool:
        """Evaluate a PCTL state formula against `state` using interpreter.

        Supports: PCTL_TRUE, PCTL_FALSE, AtomicProposition, Negation,
        Disjunction, Conjunction, Implication.
        """
        if isinstance(formula, tlm.TLM_TRUE):
            return True
        if isinstance(formula, tlm.TLM_FALSE):
            return False
        if isinstance(formula, tlm.AtomicProposition):
            return self.interpreter.lab_eval(state, formula)
        if isinstance(formula, tlm.Negation):
            return not self._eval_state_formula(state, formula.phi)
        if isinstance(formula, tlm.Disjunction):
            return self._eval_state_formula(state, formula.phi1) or self._eval_state_formula(state, formula.phi2)
        if isinstance(formula, tlm.Conjunction):
            return self._eval_state_formula(state, formula.phi1) and self._eval_state_formula(state, formula.phi2)
        if isinstance(formula, tlm.Implication):
            return (not self._eval_state_formula(state, formula.phi1)) or self._eval_state_formula(state, formula.phi2)
        raise ValueError(f"Unsupported PCTL state formula: {formula}")