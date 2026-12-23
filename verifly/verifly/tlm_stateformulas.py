from abc import ABC

from verifly.abstract_interpreter import AbstractInterpreterTransformationInterface


class StateFormula(ABC):
    """Abstract base class for TLM state formulas."""
    pass

class AtomicProposition(StateFormula):
    def __init__(self, label, value):
        self.label = label
        self.value = value

    def _constant(self):
        self._constant = True

class TLM_TRUE(StateFormula):
    def __init__(self):
        pass

class TLM_FALSE(StateFormula):
    def __init__(self):
        pass

class Negation(StateFormula):
    def __init__(self, phi: StateFormula):
        self.phi = phi

class Disjunction(StateFormula):
    def __init__(self, phi1: StateFormula, phi2: StateFormula):
        self.phi1 = phi1
        self.phi2 = phi2

class Conjunction(StateFormula):
    def __init__(self, phi1: StateFormula, phi2: StateFormula):
        self.phi1 = phi1
        self.phi2 = phi2

class Implication(StateFormula):
    def __init__(self, phi1: StateFormula, phi2: StateFormula):
        self.phi1 = phi1
        self.phi2 = phi2

class ModelBinding(StateFormula):
    def __init__(self, phi: StateFormula, modelLabel: str):
        self.phi = phi
        self.modelLabel = modelLabel

class ModelTransformation(StateFormula):
    def __init__(self, phi:StateFormula, transformation:AbstractInterpreterTransformationInterface):
        self.phi = phi
        self.transformation = transformation

