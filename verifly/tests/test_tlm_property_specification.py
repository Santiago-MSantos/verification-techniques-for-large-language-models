from __future__ import annotations

import unittest

from verifly.one_way_on_the_fly import OnTheFlyChecker
from verifly.property_specification import TLMPropertySpecification
from verifly.tlm_pathformulas import BoundedUntil, StateFormula
from verifly.tlm_stateformulas import (
    AtomicProposition,
    Conjunction,
    ModelTransformation,
    Negation,
)
from verifly.tlm_statepathformulas import ProbInterval


class BranchingInterpreter:
    batch_size = 1

    def lab_eval(self, state, proposition):
        return proposition.label in state

    def next(self, states):
        return [
            [
                (("safe", "target"), 0.25),
                (("safe", "other"), 0.75),
            ]
            for _ in states
        ]


class TransformedBranchingInterpreter(BranchingInterpreter):
    def next(self, states):
        return [
            [
                (("safe", "target"), 0.75),
                (("safe", "other"), 0.25),
            ]
            for _ in states
        ]


class ChangeToTargetInterpreter:
    def __init__(self, base_interpreter):
        self.base_interpreter = base_interpreter

    def transform(self, interpreter):
        self.input_interpreter = interpreter
        return TransformedBranchingInterpreter()


class TLMPropertySpecificationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.interpreter = BranchingInterpreter()
        self.checker = OnTheFlyChecker(self.interpreter)
        self.safe = AtomicProposition("safe", True)
        self.target = AtomicProposition("target", True)
        self.unsafe = AtomicProposition("unsafe", True)
        self.state_condition = Conjunction(self.target, Negation(self.unsafe))

    def test_state_formula_is_decided_without_expanding(self) -> None:
        property_spec = TLMPropertySpecification(self.interpreter, self.state_condition)

        self.assertEqual(property_spec.label_state(("safe",)), "NO")
        self.assertEqual(property_spec.label_state(("target",)), "YES")
        self.assertEqual(
            self.checker.check_property_specification(("safe",), property_spec),
            0.0,
        )

    def test_bounded_until_uses_state_formula_operands(self) -> None:
        path_formula = BoundedUntil(
            StateFormula(self.safe),
            StateFormula(self.target),
            k=1,
        )
        property_spec = TLMPropertySpecification(self.interpreter, path_formula)

        self.assertAlmostEqual(
            self.checker.check_property_specification(("safe",), property_spec),
            0.25,
        )

    def test_probability_interval_evaluates_bounded_until(self) -> None:
        path_formula = BoundedUntil(
            StateFormula(self.safe),
            StateFormula(self.target),
            k=1,
        )
        state_formula = ProbInterval(path_formula, 0.2, 0.3)
        property_spec = TLMPropertySpecification(self.interpreter, state_formula)

        self.assertEqual(property_spec.label_state(("safe",)), "YES")
        self.assertEqual(
            self.checker.check_property_specification(("safe",), property_spec),
            1.0,
        )

    def test_model_transformation_is_scoped_to_wrapped_path_formula(self) -> None:
        path_formula = BoundedUntil(
            StateFormula(self.safe),
            StateFormula(self.target),
            k=1,
        )
        wrapped_formula = ProbInterval(path_formula, 0.7, 0.8)
        formula = ModelTransformation(
            phi=wrapped_formula,
            transformation=ChangeToTargetInterpreter(self.interpreter),
        )
        property_spec = TLMPropertySpecification(self.interpreter, formula)

        self.assertEqual(property_spec.label_state(("safe",)), "YES")
        self.assertEqual(
            self.checker.check_property_specification(("safe",), property_spec),
            1.0,
        )
        self.assertEqual(property_spec.interpreter, self.interpreter)
        self.assertIs(property_spec.interpreter, self.interpreter)
        self.assertAlmostEqual(
            self._base_target_probability(("safe",)),
            0.25,
        )

    def _base_target_probability(self, state):
        path_formula = BoundedUntil(
            StateFormula(self.safe),
            StateFormula(self.target),
            k=1,
        )
        property_spec = TLMPropertySpecification(self.interpreter, path_formula)
        return property_spec._evaluate_path_formula(state, path_formula)


if __name__ == "__main__":
    unittest.main()
