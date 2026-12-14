from __future__ import annotations

import unittest

from verifly import Automaton


class AutomatonTests(unittest.TestCase):
    def setUp(self) -> None:
        states = ["even", "odd"]
        vocabulary = ["0", "1"]
        transitions = {
            "even": {"0": "even", "1": ("odd", 0.5)},
            "odd": {"0": "odd", "1": ("even", 2.0)},
        }
        self.automaton = Automaton(
            states=states,
            vocabulary=vocabulary,
            transition_function=transitions,
            start_state="even",
            accepting_states=["even"],
        )

    def test_accept_single_string(self) -> None:
        self.assertTrue(self.automaton.accept("1010"))
        self.assertTrue(self.automaton.accept("101"))

    def test_run_returns_final_state_and_weight(self) -> None:
        final_state, weight = self.automaton.run("1010")
        self.assertEqual(final_state, "even")
        self.assertAlmostEqual(weight, 1.0)

    def test_accept_many(self) -> None:
        self.assertEqual(
            self.automaton.accept_many(["", "1", "10", "101"]),
            [True, False, False, True],
        )

    def test_run_many(self) -> None:
        results = self.automaton.run_many(["", "1", "10"])
        self.assertEqual([state for state, _ in results], ["even", "odd", "odd"])
        self.assertEqual([round(weight, 6) for _, weight in results], [1.0, 0.5, 0.5])

    def test_unknown_symbol_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.automaton.accept("2")


if __name__ == "__main__":
    unittest.main()