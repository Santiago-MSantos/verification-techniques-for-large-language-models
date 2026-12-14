# Verifly

Verifly is a small workspace for on-the-fly verification of state machines.

## Automaton example

```python
from verifly import Automaton

states = ["even", "odd"]
alphabet = ["0", "1"]

transitions = {
    "even": {"0": "even", "1": "odd"},
    "odd": {"0": "odd", "1": "even"},
}

automaton = Automaton(
    states=states,
    vocabulary=alphabet,
    transition_function=transitions,
    start_state="even",
    accepting_states=["even"],
)

assert automaton.accept("1010") is True
assert automaton.accept("101") is True
assert automaton.accept_many(["", "1", "10", "101"]) == [True, False, False, True]
```

## Run tests

```bash
python -m unittest discover -s tests
```
