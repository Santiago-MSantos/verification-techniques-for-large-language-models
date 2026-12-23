from abc import ABC
from verifly.abstract_interpreter import AbstractInterpreterInterface
from verifly.tlm_stateformulas import TLM_TRUE, AtomicProposition, Negation
from verifly.trace import Trace


class PathFormula(ABC):
    """Abstract base class for path formulas."""
    pass

class IndexFormula(PathFormula):
    """Represents an index formula in TLM."""
    def __init__(self, index: int):
        self.index = index

class StateFormula(PathFormula):
    """Represents a state formula in TLM."""
    def __init__(self, phi: AtomicProposition):
        self.phi = phi

class IndexBinding(PathFormula):
    """Represents an index binding in TLM."""
    def __init__(self, index: int, phi: AtomicProposition):
        self.index = index
        self.phi = phi

class ValidityCondition(PathFormula):
    """Represents a validity condition in TLM. x corresponds to the initial index of the trace to check"""
    def __init__(self, theta:AbstractInterpreterInterface, x:str):
        self.theta = theta
        self.x = x

    @staticmethod
    def validate_condition(model_env: dict, index_env: dict, x:str, theta:AbstractInterpreterInterface, trace:Trace):
        """Validate the condition theta from index x to the end of the current trace."""
        # Check if x is a valid index in the trace
        start_index = index_env.get(x, -1)

        if start_index < 0 or start_index >= len(trace):
            raise ValueError(f"Index {x} is out of bounds for the trace of length {len(trace)}.")


        # Get the state at index x
        state_at_x = trace[start_index]

        # Evaluate theta at state_at_x using the model_env and index_env
        result = theta.evaluate(state_at_x, model_env=model_env, index_env=index_env)

        return result

class Negation(PathFormula):
    """Represents a negation of a path formula in TLM."""
    def __init__(self, phi : PathFormula):
        self.phi = phi

class Disjunction(PathFormula):
    """Represents a disjunction of two path formulas in TLM."""
    def __init__(self, phi1: PathFormula, phi2: PathFormula):
        self.phi1 = phi1
        self.phi2 = phi2 

class BoundedUntil(PathFormula):
    def __init__(self, phi1:PathFormula, phi2:PathFormula, k:int):
        self.phi1 = phi1
        self.phi2 = phi2
        self.k = k

# Using BoundedUntil to define eventually and always
def eventually(phi, k):
    return BoundedUntil(TLM_TRUE(), phi, k)

# Esto se rompe :(
def always(phi, k):
    return Negation(eventually(Negation(phi), k))