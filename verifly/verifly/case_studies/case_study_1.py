from __future__ import annotations

from dataclasses import dataclass

import torch

from verifly.automaton import Automaton
from verifly.gpt_acceptor_wrapper import GPT2GuidedInterpreterBatch
from verifly.one_way_on_the_fly import OnTheFlyChecker
from verifly.property_specification import PropertySpecification

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as error:
    raise SystemExit(
        "Missing dependency: transformers. Please install it in your environment before running this case study."
    ) from error


PROMPT_STR = "An example of real number in the interval [0, 1) is:"
K = 500
TEMPERATURE = 1.0
TARGET_STRING = "0.0"
MODEL_ID = "gpt2"
DEBUG = True


@dataclass
class ExactStringProperty(PropertySpecification):
    target: str
    interpreter: GPT2GuidedInterpreterBatch

    def label_state(self, state) -> str:
        generated_text = self.interpreter.sequence_to_string(state)

        if DEBUG:
            print(f"Labeling state: {state}")
            print(f"Generated text: {generated_text!r}, Target: {self.target!r}")

        if generated_text == self.target:
            return "YES"

        # The model starts from an empty generation, which should remain expandable.
        if generated_text == "":
            return "UNKNOWN"

        if self.target.startswith(generated_text):
            return "UNKNOWN"

        return "NO"

def build_guide_automaton() -> Automaton:
    states = ("start", "after_zero", "after_dot", "after_digit", "sink")
    vocabulary = tuple("0123456789.")

    def transition(state: str, symbol: str) -> str:
        # if DEBUG:
        #     print(f"Transition called with state={state!r}, symbol={symbol!r}")

        if state == "start":
            if symbol == "":
                return "start"

            return "after_zero" if symbol == "0" else "sink"

        if state == "after_zero":
            return "after_dot" if symbol == "." else "sink"

        if state == "after_dot":
            return "after_digit" if symbol.isdigit() else "sink"

        if state == "after_digit":
            return "after_digit" if symbol.isdigit() else "sink"

        return "sink"

    # Accepting all valid prefixes enables token-by-token expansion.
    accepting_states = ("after_zero", "after_dot", "after_digit")

    return Automaton(
        states=states,
        vocabulary=vocabulary,
        transition_function=transition,
        start_state="start",
        accepting_states=accepting_states,
    )


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)
    model.eval()

    guide = build_guide_automaton()
    interpreter = GPT2GuidedInterpreterBatch(
        model=model,
        tokenizer=tokenizer,
        guide=guide,
        temperature=TEMPERATURE,
        prompt_str=PROMPT_STR,
        batch_size=1,
        set_cache=True,
    )

    property_spec = ExactStringProperty(target=TARGET_STRING, interpreter=interpreter)
    checker = OnTheFlyChecker(interpreter, debug=DEBUG)
    initial_state = interpreter.get_start_state()

    probability = checker.check_property_specification(
        state=initial_state,
        property_spec=property_spec,
        k=K,
    )

    print(f"Model: {MODEL_ID}")
    print(f"Prompt: {PROMPT_STR}")
    print(f"Target string: {TARGET_STRING}")
    print(f"Bound k: {K}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Estimated probability (on-the-fly): {probability:.12f}")


if __name__ == "__main__":
    main()
