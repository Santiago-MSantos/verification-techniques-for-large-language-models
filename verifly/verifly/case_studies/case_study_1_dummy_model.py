from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn

from verifly.automaton import Automaton
from verifly.gpt_acceptor_wrapper import GPT2GuidedInterpreterBatch
from verifly.one_way_on_the_fly import OnTheFlyChecker
from verifly.property_specification import PropertySpecification


class DummyTokenizer:
    def __init__(self) -> None:
        tokens = tuple("0123456789.") + ("<unk>", "<bos>", "<eos>", "<pad>")
        self._vocab = {token: token_id for token_id, token in enumerate(tokens)}
        self.unk_token = "<unk>"
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.unk_token_id = self._vocab[self.unk_token]
        self.bos_token_id = self._vocab[self.bos_token]
        self.eos_token_id = self._vocab[self.eos_token]
        self.pad_token_id = self._vocab[self.pad_token]
        self.vocab_size = len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def convert_ids_to_tokens(self, token_ids: int | list[int]) -> str | list[str]:
        inverse_vocab = {token_id: token for token, token_id in self._vocab.items()}
        if isinstance(token_ids, int):
            return inverse_vocab[token_ids]
        return [inverse_vocab[token_id] for token_id in token_ids]

    def convert_tokens_to_string(self, tokens: list[str]) -> str:
        return "".join(tokens)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab.get(token, self.unk_token_id)

    def __call__(
        self,
        texts: list[str],
        padding: bool = True,
        return_tensors: str = "pt",
        add_special_tokens: bool = True,
    ) -> dict[str, torch.Tensor]:
        encoded = []
        for text in texts:
            token_ids = [self._vocab.get(character, self.unk_token_id) for character in text]
            if add_special_tokens:
                token_ids.insert(0, self.bos_token_id)
            encoded.append(token_ids or [self.bos_token_id])

        max_length = max(len(token_ids) for token_ids in encoded)
        input_ids = [
            token_ids + [self.pad_token_id] * (max_length - len(token_ids))
            for token_ids in encoded
        ]
        return {"input_ids": torch.tensor(input_ids, dtype=torch.long)}


class UniformLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, pad_token_id: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.config = SimpleNamespace(pad_token_id=pad_token_id)
        self.register_buffer("_device_anchor", torch.empty(0))

    @property
    def device(self) -> torch.device:
        return self._device_anchor.device

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        logits = torch.zeros(
            (*input_ids.shape, self.vocab_size),
            device=input_ids.device,
            dtype=torch.float32,
        )
        return SimpleNamespace(logits=logits)


PROMPT_STR = "An example of real number in the interval [0, 1) is:"
K = 500
TEMPERATURE = 1.0
TARGET_STRING = "0.0"
MODEL_ID = "uniform-dummy"
DEBUG = True


@dataclass
class ExactStringProperty(PropertySpecification):
    target: str
    interpreter: GPT2GuidedInterpreterBatch

    def label_state(self, state, **kwargs) -> str:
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
    tokenizer = DummyTokenizer()
    model = UniformLanguageModel(tokenizer.vocab_size, tokenizer.pad_token_id)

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
        allowed_token_strings=tuple("0123456789."),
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
