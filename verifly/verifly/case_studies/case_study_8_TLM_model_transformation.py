from __future__ import annotations

import copy
import math
from types import SimpleNamespace

import torch
from torch import nn

from verifly.abstract_interpreter import (
    AbstractInterpreterInterface,
    AbstractInterpreterTransformationInterface,
)
from verifly.automaton import Automaton
from verifly.gpt_acceptor_wrapper import GPT2GuidedInterpreterBatch
from verifly.one_way_on_the_fly import OnTheFlyChecker
from verifly.property_specification import TLMPropertySpecification
from verifly.tlm_pathformulas import BoundedUntil
from verifly.tlm_stateformulas import (
    AtomicProposition,
    ModelTransformation,
    StateFormula,
    TLM_TRUE,
)
from verifly.tlm_statepathformulas import ProbInterval


class DummyTokenizer:
    def __init__(self) -> None:
        tokens = tuple("01") + ("<unk>", "<bos>", "<eos>", "<pad>")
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


class OneLowProbLanguageModel(nn.Module):
    def __init__(self, tokenizer: DummyTokenizer) -> None:
        super().__init__()
        self.vocab_size = tokenizer.vocab_size
        self.one_token_id = tokenizer.convert_tokens_to_ids("1")
        self.config = SimpleNamespace(pad_token_id=tokenizer.pad_token_id)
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
        logits[..., self.one_token_id] = -3.0
        return SimpleNamespace(logits=logits)


class SetTemperatureTransformation(AbstractInterpreterTransformationInterface):
    def __init__(self, temperature: float) -> None:
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be a finite positive number")
        self.temperature = temperature

    def transform(
        self,
        interpreter: AbstractInterpreterInterface,
    ) -> AbstractInterpreterInterface:
        if not isinstance(interpreter, GPT2GuidedInterpreterBatch):
            raise TypeError("SetTemperatureTransformation requires a GPT2GuidedInterpreterBatch")
        transformed = copy.copy(interpreter)
        transformed.temperature = self.temperature
        transformed._next_cache = {} if interpreter._next_cache is not None else None
        return transformed


INITIAL_TEMPERATURE = 1.0
TRANSFORMED_TEMPERATURE = 3.0
PROMPT_STR = "Choose a binary digit: "
MODEL_ID = "one-lowprob-dummy"


def build_interpreter() -> GPT2GuidedInterpreterBatch:
    tokenizer = DummyTokenizer()
    model = OneLowProbLanguageModel(tokenizer)
    guide = Automaton(
        states=("valid", "sink"),
        vocabulary=("0", "1"),
        transition_function=lambda state, symbol: (
            "valid" if state == "valid" and symbol in ("0", "1") else "sink"
        ),
        start_state="valid",
        accepting_states=("valid",),
    )
    return GPT2GuidedInterpreterBatch(
        model=model,
        tokenizer=tokenizer,
        guide=guide,
        temperature=INITIAL_TEMPERATURE,
        prompt_str=PROMPT_STR,
        batch_size=1,
        set_cache=False,
        allowed_token_strings=("0", "1"),
    )


def probability_formula() -> ProbInterval:
    one = AtomicProposition(label="1", value=True)
    return ProbInterval(
        BoundedUntil(TLM_TRUE(), one, k=1),
        lower_bound=0.1,
        upper_bound=0.3,
    )


def check_state_formula(
    interpreter: GPT2GuidedInterpreterBatch,
    formula: StateFormula,
) -> float:
    return OnTheFlyChecker(interpreter).check_property_specification(
        state=interpreter.get_start_state(),
        property_spec=TLMPropertySpecification(interpreter, formula),
    )


def main() -> None:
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

    print(f"Model: {MODEL_ID}")
    print("Formula: P[true U<=1 1] in [0.1, 0.3]")
    print(f"Original model result: {original_result:.0f}")
    print(f"Transformed model result: {transformed_result:.0f}")
    print(f"Original interpreter temperature: {interpreter.temperature:.2f}")


if __name__ == "__main__":
    main()
