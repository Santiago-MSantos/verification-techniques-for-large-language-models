from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from verifly.automaton import Automaton
from verifly.gpt_acceptor_wrapper import GPT2GuidedInterpreterBatch
from verifly.one_way_on_the_fly import OnTheFlyChecker
from verifly.tlm_pathformulas import BoundedUntil
from verifly.tlm_stateformulas import (
    AtomicProposition,
    Conjunction,
    Negation,
    TLM_TRUE,
)
from verifly.tlm_statepathformulas import ProbInterval
from verifly.property_specification import TLMPropertySpecification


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


PROMPT_STR = "Choose a binary digit: "
K = 1
TEMPERATURE = 1.0
MODEL_ID = "uniform-binary-dummy"
DEBUG = False

def build_guide_automaton() -> Automaton:
    states = ("valid", "sink")
    vocabulary = tuple("01")

    def transition(state: str, symbol: str) -> str:
        return "valid" if state == "valid" and symbol in vocabulary else "sink"

    return Automaton(
        states=states,
        vocabulary=vocabulary,
        transition_function=transition,
        start_state="valid",
        accepting_states=("valid",),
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
        allowed_token_strings=tuple("01"),
    )

    zero = AtomicProposition(label="0", value=True)
    one = AtomicProposition(label="1", value=True)
    checker = OnTheFlyChecker(interpreter, debug=DEBUG)
    initial_state = interpreter.get_start_state()

    state_formula = Conjunction(one, Negation(zero))
    state_property = TLMPropertySpecification(interpreter, state_formula)
    state_result = checker.check_property_specification(
        state=initial_state,
        property_spec=state_property,
    )

    path_formula = BoundedUntil(
        TLM_TRUE(),
        one,
        k=K,
    )
    path_property = TLMPropertySpecification(interpreter, path_formula)
    probability = checker.check_property_specification(
        state=initial_state,
        property_spec=path_property,
    )

    interval_formula = ProbInterval(path_formula, lower_bound=0.5, upper_bound=0.5)
    interval_property = TLMPropertySpecification(interpreter, interval_formula)
    interval_result = checker.check_property_specification(
        state=initial_state,
        property_spec=interval_property,
    )

    print(f"Model: {MODEL_ID}")
    print(f"Prompt: {PROMPT_STR}")
    print(f"State formula result at the initial state: {state_result:.1f}")
    print("Path formula: true U<=1 1")
    print(f"Probability of the path formula: {probability:.12f}")
    print("State formula: P[true U<=1 1] = 0.5")
    print(f"Probability-interval formula result: {interval_result:.1f}")
    print(f"Temperature: {TEMPERATURE}")


if __name__ == "__main__":
    main()
