from pythautomata.base_types.alphabet import Alphabet
from pythautomata.base_types.symbol import SymbolStr
from pythautomata.automata.wheighted_automaton_definition.weighted_state import WeightedState
from pythautomata.automata.wheighted_automaton_definition.probabilistic_deterministic_finite_automaton import \
    ProbabilisticDeterministicFiniteAutomaton

# Alphabet symbols
dot = SymbolStr(".")
e_sym = SymbolStr("e")
minus = SymbolStr("-")
digits = [SymbolStr(str(d)) for d in range(10)]
zero = SymbolStr("0")
digits_without_zero = [SymbolStr(str(d)) for d in range(1, 10)]

all_symbols = digits + [zero, dot, e_sym, minus]
alphabet = Alphabet(frozenset(all_symbols))

def get_scientific_notation_alphabet():
    return alphabet

def get_scientific_notation_wfa(terminal_symbol: SymbolStr):
    """
    Guessed WFA for scientific notation numbers.
    - 9 real states: 
    - 1 hole state
    - allowed transitions weight=1
    - missing transitions -> hole with weight=0
    Accepting (terminal) states: s2 (integer), s4 (fraction), s7 (exponent digits)
    """
    # Create 9 real states
    s0 = WeightedState("lamda", 1, 0, terminal_symbol)   # initial
    s1 = WeightedState("-", 0, 0, terminal_symbol)   # after leading sign
    s9 = WeightedState("zero", 0, 1, terminal_symbol) # zero state
    s2 = WeightedState("integer", 0, 1, terminal_symbol)   # integer (accept)
    s3 = WeightedState("dot", 0, 0, terminal_symbol)   # saw dot, need fraction digit
    s4 = WeightedState("fraction", 0, 1, terminal_symbol)   # fraction (accept)
    s5 = WeightedState("e", 0, 0, terminal_symbol)   # after 'e'
    s7 = WeightedState("exponent digit", 0, 1, terminal_symbol)   # exponent digits (accept)
    s10 = WeightedState("exponent negative", 0, 0, terminal_symbol)

    # Hole state (collects all unspecified transitions with weight 0)
    hole = WeightedState("hole", 0, 0, terminal_symbol)

    # ---------- Transitions with weight = 1 (guessed but realistic) ----------
    # s0: start: optional sign, digit -> integer, or dot -> dot-without-leading-digit
    s0.add_transition(minus, s1, 1)
    for d in digits_without_zero:
        s0.add_transition(d, s2, 1)
    s0.add_transition(dot, hole, 0)  # DO NOT allow ".123" style
    s0.add_transition(zero, s9, 1)

    # s1: after leading '+'/'-': expect digit or dot
    for d in digits_without_zero:
        s1.add_transition(d, s2, 1)
    s1.add_transition(zero, s9, 1)

    # s9: Zero state
    s9.add_transition(dot, s3, 1)

    # s2: integer part (accepting)
    for d in digits:
        s2.add_transition(d, s2, 1)
    s2.add_transition(dot, s3, 1)   # integer -> dot (need fraction digits afterwards)
    s2.add_transition(e_sym, s5, 1) # integer -> exponent

    # s3: saw dot but no fraction digit yet -> require at least one digit
    for d in digits:
        s3.add_transition(d, s4, 1)

    # s4: fraction part (accepting)
    for d in digits:
        s4.add_transition(d, s4, 1)
    s4.add_transition(e_sym, s5, 1) # fraction -> exponent

    # s5: after 'e' -> allow optional sign or direct digit
    for d in digits:
        s5.add_transition(d, s7, 1)
    s5.add_transition(minus, s10, 1)

    # s10: after e- -> digits
    for d in digits:
        s10.add_transition(d, s7, 1)

    # s7: exponent digits (accepting)
    for d in digits:
        s7.add_transition(d, s7, 1)

    # --------------- collect states ---------------
    states = frozenset([s0, s1, s2, s3, s4, s5, s7, s9, s10, hole])

    # Fill *all missing* transitions with (symbol -> hole, weight = 0)
    for state in states:
        for sym in alphabet.symbols:
            if sym not in state.transitions_set:
                state.add_transition(sym, hole, 0)

    comparator = None
    return ProbabilisticDeterministicFiniteAutomaton(
        alphabet,
        states,
        terminal_symbol,
        comparator,
        "Scientific_Notation_Guess_WFA",
        check_is_probabilistic=False
    )