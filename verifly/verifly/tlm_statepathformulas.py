from verifly.tlm_pathformulas import PathFormula

class ExistsPath:
    def __init__(self, varphi:PathFormula):
        self.varphi = varphi

class ProbInterval:
    def __init__(self, varphi:PathFormula, lower_bound:float, upper_bound:float):
        self.varphi = varphi
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound