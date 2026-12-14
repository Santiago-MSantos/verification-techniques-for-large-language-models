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
BOUND_K = 6
TOP_K = 500
TEMPERATURE = 1.0
TARGET_PREFIX = "0.0"
MODEL_ID = "gpt2"
DEBUG = False

# Generate target strings dynamically based on BOUND_K
# Each target has length = BOUND_K to require full exploration depth
def _generate_target_strings(prefix: str, total_length: int) -> tuple[str, ...]:
    """Generate all strings of the given length that start with the prefix and use only digit extensions."""
    from itertools import product
    num_extra_chars = total_length - len(prefix)
    if num_extra_chars < 0:
        raise ValueError(f"Target length {total_length} is shorter than prefix length {len(prefix)}")
    return tuple("".join([prefix] + list(chars)) for chars in product("0123456789", repeat=num_extra_chars))

TARGET_STRINGS = _generate_target_strings(TARGET_PREFIX, BOUND_K)


@dataclass
class ExactTargetSetProperty(PropertySpecification):
    targets: tuple[str, ...]
    interpreter: GPT2GuidedInterpreterBatch

    def label_state(self, state) -> str:
        generated_text = self.interpreter.sequence_to_string(state)

        if DEBUG:
            print(f"Labeling state: {state}")
            print(f"Generated text: {generated_text!r}, Targets: {self.targets!r}")

        if generated_text in self.targets:
            return "YES"

        # The model starts from an empty generation, which should remain expandable.
        if generated_text == "":
            return "UNKNOWN"

        if any(target.startswith(generated_text) for target in self.targets) and self._accepted_by_guide(generated_text):
            return "UNKNOWN"

        return "NO"

    def _accepted_by_guide(self, text: str) -> bool:
        try:
            return self.interpreter.guide.accept(text)
        except ValueError:
            return False


def build_guide_automaton() -> Automaton:
    states = ("start", "after_zero", "after_dot", "after_digit", "sink")
    vocabulary = tuple("0123456789.")

    def transition(state: str, symbol: str) -> str:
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
        allowed_token_strings=guide.vocabulary,
        top_k=TOP_K,
        temperature=TEMPERATURE,
        prompt_str=PROMPT_STR,
        batch_size=1,
        set_cache=True,
    )

    property_spec = ExactTargetSetProperty(targets=TARGET_STRINGS, interpreter=interpreter)
    checker = OnTheFlyChecker(interpreter, debug=DEBUG)
    initial_state = interpreter.get_start_state()

    result = checker.check_property_specification(
        state=initial_state,
        property_spec=property_spec,
        k=BOUND_K,
        return_yes_states=True,
        return_unknown_states=True,
    )

    # Support backward-compatible return formats
    if isinstance(result, tuple) and len(result) == 3:
        probability, yes_states, unknown_states = result
    elif isinstance(result, tuple):
        probability, yes_states = result
        unknown_states = []
    else:
        probability = result
        yes_states = []
        unknown_states = []

    print(f"Model: {MODEL_ID}")
    print(f"Prompt: {PROMPT_STR}")
    print(f"Target prefix: {TARGET_PREFIX}")
    print(f"Target strings: {TARGET_STRINGS}")
    print(f"Bound k: {BOUND_K}")
    print(f"Top-k: {TOP_K}")
    print(f"Temperature: {TEMPERATURE}")
    print(f"Estimated probability (on-the-fly): {probability:.12f}")

    # Print individual YES states and their contributed probabilities
    if yes_states:
        print("\nYES states and their probabilities (sorted):")
        for s, p in sorted(yes_states, key=lambda item: item[1], reverse=True):
            text = interpreter.sequence_to_string(s)
            print(f"State: {text!r} -> Probability: {p:.12f}")
    else:
        print("No YES states found within the exploration bound.")

    # Print individual UNKNOWN states and their probabilities
    if unknown_states:
        print("\nUNKNOWN states and their probabilities (sorted):")
        for s, p in sorted(unknown_states, key=lambda item: item[1], reverse=True):
            text = interpreter.sequence_to_string(s)
            print(f"State: {text!r} -> Probability: {p:.12f}")
    else:
        print("No UNKNOWN states found within the exploration bound.")


if __name__ == "__main__":
    main()