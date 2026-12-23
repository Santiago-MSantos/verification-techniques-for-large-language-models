from abc import ABC
from verifly.abstract_interpreter import AbstractInterpreterInterface
from verifly.tlm_stateformulas import TLM_TRUE, AtomicProposition, Negation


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
    """Represents a validity condition in TLM."""
    def __init__(self, phi: AtomicProposition):
        self.phi = phi

class Negation(PathFormula):
    """Represents a negation of a path formula in TLM."""
    def __init__(self, theta: AbstractInterpreterInterface, index: int):
        self.index = index
        self.theta = theta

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