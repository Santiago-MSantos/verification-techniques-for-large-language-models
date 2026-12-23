from abc import ABC, abstractmethod
from typing import Any

from verifly import tlm_pathformulas
from verifly.trace import Trace
from . import tlm_stateformulas
from . import tlm_statepathformulas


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
    """Evaluate TLM state formulas and bounded-until path formulas.

    State formulas receive a definite YES/NO label. A bounded-until path
    formula uses UNKNOWN when the current state satisfies its left operand
    but not its target, allowing the on-the-fly checker to continue exploring.
    """

    def __init__(self, interpreter, phi1, phi2=None):
        self.interpreter = interpreter

        if isinstance(phi1, tlm_pathformulas.BoundedUntil):
            self.formula_kind = "bounded_until"
            self.phi1 = self._unwrap_state_formula(phi1.phi1)
            self.phi2 = self._unwrap_state_formula(phi1.phi2)
            self.k = phi1.k
        elif phi2 is not None:
            self.formula_kind = "bounded_until"
            self.phi1 = self._unwrap_state_formula(phi1)
            self.phi2 = self._unwrap_state_formula(phi2)
            self.k = getattr(phi2, "k", None)
        else:
            self.formula_kind = "state"
            self.state_formula = phi1
            self.k = None
        self.property_type = "tlm"

    @staticmethod
    def _unwrap_state_formula(formula):
        if isinstance(formula, tlm_pathformulas.StateFormula):
            return formula.phi
        return formula

    
    def description(self):
        return "TLM property specification"

    def label_state(self, state: Any, **kwargs) -> str:
        if self.formula_kind == "state":
            return "YES" if self._eval_state_formula(state, self.state_formula, **kwargs) else "NO"

        # YES if phi2 holds
        if self._eval_state_formula(state, self.phi2, **kwargs):
            return "YES"
        # NO if phi1 does not hold
        if not self._eval_state_formula(state, self.phi1, **kwargs):
            return "NO"
        return "UNKNOWN"
    
    def _evaluate_path_formula(
        self,
        state: Any,
        path_formula: tlm_pathformulas.PathFormula,
        trace : Trace, #Trace to check the path formula against
        interpreter=None,
        current_index = 0, #Position in the trace
        **kwargs,
    ) -> float:
        """Evaluate a state test or bounded-until formula from ``state``."""
        if interpreter is None:
            interpreter = self.interpreter

        if isinstance(path_formula, tlm_pathformulas.StateFormula):
            return float(self._eval_state_formula(state, path_formula.phi, interpreter=interpreter, **kwargs))
        if isinstance(path_formula, tlm_pathformulas.IndexBinding):
            index_env = kwargs.get("index_env")
            if index_env is None:
                index_env = {}
            index_env[path_formula.index] = current_index
            kwargs["index_env"] = index_env
            return self._evaluate_path_formula(state, path_formula.varphi, trace=trace,interpreter=interpreter, current_index=current_index, **kwargs)
        elif isinstance(path_formula, tlm_pathformulas.ValidityCondition):
            index_env = kwargs.get("index_env")
            model_env = kwargs.get("model_env")
            if model_env is None:
                model_env = {}
            if index_env is None:
                index_env = {}
            return float(tlm_pathformulas.ValidityCondition.validate_condition(model_env, index_env, path_formula.x, path_formula.theta, trace))
        elif isinstance(path_formula, tlm_pathformulas.BoundedUntil):
            if path_formula.k < 0:
                raise ValueError("BoundedUntil requires a non-negative bound")

            phi1 = self._unwrap_state_formula(path_formula.phi1)
            phi2 = self._unwrap_state_formula(path_formula.phi2)
            if self._eval_state_formula(state, phi2, interpreter=interpreter, **kwargs):
                return 1.0
            if not self._eval_state_formula(state, phi1, interpreter=interpreter, **kwargs) or path_formula.k == 0:
                return 0.0

            next_formula = tlm_pathformulas.BoundedUntil(
                path_formula.phi1,
                path_formula.phi2,
                path_formula.k - 1,
            )
            return sum(
                probability * self._evaluate_path_formula(
                    next_state,
                    next_formula,
                    trace=trace,
                    interpreter=interpreter,
                    current_index=current_index,
                    **kwargs,
                )
                for next_state, probability in interpreter.next([state])[0]
            )
        else:
            raise ValueError(f"Unsupported TLM path formula: {path_formula}")

        '''if isinstance(path_formula, tlm_pathformulas.StateFormula):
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
            return float(self._eval_state_formula(state, path_formula.phi, **kwargs))'''

    
    def _eval_state_formula(self, state: Any, formula, interpreter=None, **kwargs) -> bool:
        """Evaluate a TLM state formula against `state` using interpreter.

        Supports: TLM_TRUE, TLM_FALSE, AtomicProposition, Negation,
        Disjunction, Conjunction, Implication, ModelBinding, ModelTransformation,
        ExistsPath, ProbInterval.
        """
        if interpreter is None:
            interpreter = self.interpreter
        model_env = kwargs.get("model_env")
        if model_env is None:
            model_env = {}

        if isinstance(formula, tlm_stateformulas.TLM_TRUE):
            return True
        if isinstance(formula, tlm_stateformulas.TLM_FALSE):
            return False
        if isinstance(formula, tlm_stateformulas.AtomicProposition):
            return interpreter.lab_eval(state, formula)
        if isinstance(formula, tlm_stateformulas.Negation):
            return not self._eval_state_formula(state, formula.phi, interpreter=interpreter, **kwargs)
        if isinstance(formula, tlm_stateformulas.Disjunction):
            return self._eval_state_formula(state, formula.phi1, interpreter=interpreter, **kwargs) or self._eval_state_formula(state, formula.phi2, interpreter=interpreter, **kwargs)
        if isinstance(formula, tlm_stateformulas.Conjunction):
            return self._eval_state_formula(state, formula.phi1, interpreter=interpreter, **kwargs) and self._eval_state_formula(state, formula.phi2, interpreter=interpreter, **kwargs)
        if isinstance(formula, tlm_stateformulas.Implication):
            return (not self._eval_state_formula(state, formula.phi1, interpreter=interpreter, **kwargs)) or self._eval_state_formula(state, formula.phi2, interpreter=interpreter, **kwargs)
        if isinstance(formula, tlm_stateformulas.ModelBinding):
            model_env[formula.modelLabel] = interpreter
            kwargs["model_env"] = model_env
            return self._eval_state_formula(state, formula.phi, interpreter=interpreter, **kwargs)
        if isinstance(formula, tlm_stateformulas.ModelTransformation):
            transformed_interpreter = formula.transformation.transform(interpreter)
            return self._eval_state_formula(
                state,
                formula.phi,
                interpreter=transformed_interpreter,
                **kwargs,
            )
        if isinstance(formula, tlm_statepathformulas.ExistsPath):
            return self._evaluate_path_formula(state, formula.varphi, trace=Trace([]), interpreter=interpreter, **kwargs) > 0
        if isinstance(formula, tlm_statepathformulas.ProbInterval):
            prob = self._evaluate_path_formula(state, formula.varphi, trace=Trace([]), interpreter=interpreter, **kwargs)
            return prob <= formula.upper_bound and prob >= formula.lower_bound 
        raise ValueError(f"Unsupported TLM state formula: {formula}")