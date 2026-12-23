from abc import ABC, abstractmethod
from typing import Any

from verifly import tlm_pathformulas
from . import tlm_stateformulas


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
    """A minimal wrapper that uses existing TLM formula objects to label states.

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
            self.phi1 = phi1 if phi2 is not None else tlm_stateformulas.TLM_TRUE()
            self.phi2 = phi2 if phi2 is not None else phi1
            self.k = getattr(self.phi2, "k", None)
        self.property_type = "tlm"

    def description(self):
        return "TLM property specification"

    def label_state(self, state: Any, **kwargs) -> str:
        # YES if phi2 holds
        if self._eval_state_formula(state, self.phi2, **kwargs):
            return "YES"
        # NO if phi1 does not hold
        if not self._eval_state_formula(state, self.phi1, **kwargs):
            return "NO"
        return "UNKNOWN"
    
    def _evaluate_path_formula(self, state: Any, path_formula: tlm_pathformulas.PathFormula) -> float:
        """Evaluate a path formula from a trace and returns a probability."""
        if isinstance(path_formula, tlm_pathformulas.IndexFormula):
            pass
        if isinstance(path_formula, tlm_pathformulas.StateFormula):
            pass
        if isinstance(path_formula, tlm_pathformulas.IndexBinding):
            pass
        if isinstance(path_formula, tlm_pathformulas.ValidityCondition):
            pass
        if isinstance(path_formula, tlm_pathformulas.Negation):
            pass
        if isinstance(path_formula, tlm_pathformulas.Disjunction):
            pass
        if isinstance(path_formula, tlm_pathformulas.BoundedUntil):
            pass
        raise ValueError(f"Unsupported TLM path formula: {path_formula}")

    
    def _eval_state_formula(self, state: Any, formula, **kwargs) -> bool:
        """Evaluate a TLM state formula against `state` using interpreter.

        Supports: TLM_TRUE, TLM_FALSE, AtomicProposition, Negation,
        Disjunction, Conjunction, Implication, ModelBinding, ModelTransformation,
        ExistsPath, ProbInterval.
        """
        model_env = kwargs.get("model_env")
        if model_env is None:
            model_env = {}

        if isinstance(formula, tlm_stateformulas.TLM_TRUE):
            return True
        if isinstance(formula, tlm_stateformulas.TLM_FALSE):
            return False
        if isinstance(formula, tlm_stateformulas.AtomicProposition):
            return self.interpreter.lab_eval(state, formula)
        if isinstance(formula, tlm_stateformulas.Negation):
            return not self._eval_state_formula(state, formula.phi, **kwargs)
        if isinstance(formula, tlm_stateformulas.Disjunction):
            return self._eval_state_formula(state, formula.phi1, **kwargs) or self._eval_state_formula(state, formula.phi2, **kwargs)
        if isinstance(formula, tlm_stateformulas.Conjunction):
            return self._eval_state_formula(state, formula.phi1, **kwargs) and self._eval_state_formula(state, formula.phi2, **kwargs)
        if isinstance(formula, tlm_stateformulas.Implication):
            return (not self._eval_state_formula(state, formula.phi1, **kwargs)) or self._eval_state_formula(state, formula.phi2, **kwargs)
        if isinstance(formula, tlm_stateformulas.ModelBinding):
            model_env[formula.modelLabel] = self.interpreter
            kwargs["model_env"] = model_env
            return self._eval_state_formula(state, formula.phi, **kwargs)
        if isinstance(formula, tlm_stateformulas.ModelTransformation):
            self.interpreter = formula.transformation.transform(self.interpreter)
            return self._eval_state_formula(state, formula.phi, **kwargs)
        if isinstance(formula, tlm_stateformulas.ExistsPath):
            return self._evaluate_path_formula(state, formula.varphi) > 0
        if isinstance(formula, tlm_stateformulas.ProbInterval):
            prob = self._evaluate_path_formula(state, formula.varphi)
            #Si usamos p_partial, acá sería una tupla
            return prob <= formula.upper_bound and prob >= formula.lower_bound 
        raise ValueError(f"Unsupported TLM state formula: {formula}")