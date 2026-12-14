class AtomicProposition:
    def __init__(self, label, value):
        self.label = label
        self.value = value

    def _constant(self):
        self._constant = True

class PCTL_TRUE:
    def __init__(self):
        pass

class PCTL_FALSE:
    def __init__(self):
        pass

class Negation:
    def __init__(self, phi:AtomicProposition):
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

# Path formulas

class Next:
    def __init__(self, phi:AtomicProposition):
        self.phi = phi

class BoundedUntil:
    def __init__(self, phi1:AtomicProposition, phi2:AtomicProposition, k:int):
        self.phi1 = phi1
        self.phi2 = phi2
        self.k = k

# Using BoundedUntil to define eventually and always
def eventually(phi, k):
    return BoundedUntil(PCTL_TRUE(), phi, k)

# Esto se rompe :(
def always(phi, k):
    return Negation(eventually(Negation(phi), k))