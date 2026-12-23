from abc import ABC

from verifly.abstract_interpreter import AbstractInterpreterTransformationInterface



class AtomicProposition:
    def __init__(self, label, value):
        self.label = label
        self.value = value

    def _constant(self):
        self._constant = True

class TLM_TRUE:
    def __init__(self):
        pass

class TLM_FALSE:
    def __init__(self):
        pass

class Negation:
    def __init__(self, phi: AtomicProposition):
        self.phi = phi

class Disjunction:
    def __init__(self, phi1:AtomicProposition, phi2:AtomicProposition):
        self.phi1 = phi1
        self.phi2 = phi2

class Conjunction:
    def __init__(self, phi1:AtomicProposition, phi2:AtomicProposition):
        self.phi1 = phi1
        self.phi2 = phi2

class Implication:
    def __init__(self, phi1:AtomicProposition, phi2:AtomicProposition):
        self.phi1 = phi1
        self.phi2 = phi2

class ModelBinding:
    def __init__(self, phi:AtomicProposition, modelLabel:str):
        self.phi = phi
        self.modelLabel = modelLabel

class ModelTransformation:
    def __init__(self, phi:AtomicProposition, transformation:AbstractInterpreterTransformationInterface):
        self.phi = phi
        self.transformation = transformation

