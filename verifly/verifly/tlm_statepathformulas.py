from verifly.tlm_pathformulas import PathFormula
from verifly.tlm_stateformulas import StateFormula


class ExistsPath(StateFormula):
    def __init__(self, varphi:PathFormula):
        self.varphi = varphi


class ProbInterval(StateFormula):
    def __init__(self, varphi:PathFormula, lower_bound:float, upper_bound:float):
        if lower_bound > upper_bound:
            raise ValueError("Lower bound cannot be greater than upper bound.")
        self.varphi = varphi
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound