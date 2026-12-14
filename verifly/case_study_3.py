from __future__ import annotations

from dataclasses import dataclass
import re

import torch

from verifly.automaton import Automaton
from verifly.qwen_acceptor_wrapper import QwenAcceptorWrapper
from verifly.one_way_on_the_fly import OnTheFlyChecker
from verifly.property_specification import PropertySpecification

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except ImportError as error:
    raise SystemExit(
        "Missing dependency: transformers. Please install it in your environment before running this case study."
    ) from error


#PROMPT_STR = "An example of a number between -1 and 1 is "
PROMPT_STR = "Generate a number between -1 and 1. Only reply with the number "
K = 4
#TOP_K = 250
#TEMPERATURE = 1.0
MODEL_ID = "Qwen/Qwen3-4B"
DEBUG = False
# Default parameters for Qwen3 models
TOP_K = 20
TEMPERATURE = 0.7
TOP_P = 0.8

@dataclass
class NegativeNumberProperty(PropertySpecification):
    interpreter: QwenAcceptorWrapper

    def label_state(self, state) -> str:
        # Qwen wrapper exposes sequence_to_string_from_tuple
        generated_text = self.interpreter.sequence_to_string_from_tuple(state)

        if DEBUG:
            print(f"Labeling state: {state}")
            print(f"Generated text: {generated_text!r}")

        # if self._is_complete_negative_number(generated_text):
        #     return "YES"

        if generated_text == "" or self._is_negative_prefix(generated_text):
            return "UNKNOWN"

        return "NO"
        # return "UNKNOWN"

    def _is_complete_negative_number(self, text: str) -> bool:
        return bool(re.fullmatch(r"-[0-9]+(?:\.[0-9]+)?", text))

    def _is_negative_prefix(self, text: str) -> bool:
        return "-" in text
        # return text == "-" or bool(re.fullmatch(r"-[0-9]+\.", text))


def build_guide_automaton() -> Automaton:
    states = ("start", "after_minus", "after_integer", "after_fraction_start", "after_fraction", "sink")
    vocabulary = tuple("0123456789.-")

    def transition(state: str, symbol: str) -> str:
        if state == "start":
            if symbol == "":
                return "start"

            return "after_minus" if symbol == "-" else "sink"

        if state == "after_minus":
            return "after_integer" if symbol.isdigit() else "sink"

        if state == "after_integer":
            if symbol.isdigit():
                return "after_integer"
            if symbol == ".":
                return "after_fraction_start"
            return "sink"

        if state == "after_fraction_start":
            return "after_fraction" if symbol.isdigit() else "sink"

        if state == "after_fraction":
            return "after_fraction" if symbol.isdigit() else "sink"

        return "sink"

    #accepting_states = ("after_integer", "after_fraction")
    accepting_states = states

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
    interpreter = QwenAcceptorWrapper(
        guide=guide,
        alphabet=guide.vocabulary,
        model=model,
        tokenizer=tokenizer,
        prompt=PROMPT_STR,
        topk=TOP_K,
        topp=None,
        debug=DEBUG,
        temperature=TEMPERATURE,
        batch_size=1,
        check_eos=True,
        allowed_token_strings=guide.vocabulary,
    )

    property_spec = NegativeNumberProperty(interpreter=interpreter)
    checker = OnTheFlyChecker(interpreter, debug=DEBUG)
    initial_state = interpreter.get_start_state()

    probability = checker.check_property_specification(
        state=initial_state,
        property_spec=property_spec,
        k=K,
        return_yes_states=True,
        return_unknown_states=True,
        return_no_states=True,
    )

    total_probability, no_states, unknown_states, yes_states = probability

    def format_group(states_with_probs):
        if not states_with_probs:
            print("  (none)")
            return

        for state, prob in states_with_probs:
            text = interpreter.sequence_to_string_from_tuple(state)
            print(f"  {text!r}  p={prob:.12f}")

    print(f"Model: {MODEL_ID}")
    print(f"Prompt: {PROMPT_STR}")
    print("Property: negative number")
    print(f"Bound k: {K}")
    print(f"Top-k: {TOP_K}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Estimated probability (on-the-fly): {total_probability:.12f}")
    print("NO sequences:")
    format_group(no_states)
    print("UNKNOWN sequences:")
    format_group(unknown_states)
    print("YES sequences:")
    format_group(yes_states)


if __name__ == "__main__":
    main()