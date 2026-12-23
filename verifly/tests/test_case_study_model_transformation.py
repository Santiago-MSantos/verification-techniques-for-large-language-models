import unittest

from verifly.case_studies.case_study_8_TLM_model_transformation import (
    INITIAL_TEMPERATURE,
    TRANSFORMED_TEMPERATURE,
    SetTemperatureTransformation,
    build_interpreter,
    check_state_formula,
    probability_formula,
)
from verifly.tlm_stateformulas import ModelTransformation


class ModelTransformationCaseStudyTests(unittest.TestCase):
    def test_interval_formula_fails_original_and_passes_transformed_model(self) -> None:
        interpreter = build_interpreter()
        formula = probability_formula()

        original_result = check_state_formula(interpreter, formula)
        transformed_result = check_state_formula(
            interpreter,
            ModelTransformation(
                phi=formula,
                transformation=SetTemperatureTransformation(TRANSFORMED_TEMPERATURE),
            ),
        )

        self.assertEqual(original_result, 0.0)
        self.assertEqual(transformed_result, 1.0)
        self.assertEqual(interpreter.temperature, INITIAL_TEMPERATURE)


if __name__ == "__main__":
    unittest.main()
