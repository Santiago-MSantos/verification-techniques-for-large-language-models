from __future__ import annotations

from types import SimpleNamespace
import unittest

import torch

from verifly.gpt_acceptor_wrapper import GPT2GuidedInterpreterBatch


class FakeTokenizer:
    def __init__(self) -> None:
        self._vocab = {
            "0": 0,
            "1": 1,
            ".": 2,
            "01": 3,
            "<bos>": 4,
            "<eos>": 5,
        }
        self.bos_token = "<bos>"
        self.eos_token = "<eos>"
        self.pad_token = None

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def convert_ids_to_tokens(self, token_ids):
        if isinstance(token_ids, int):
            return self._token_for_id(token_ids)
        return [self._token_for_id(token_id) for token_id in token_ids]

    def convert_tokens_to_string(self, tokens) -> str:
        return "".join(tokens)

    def convert_tokens_to_ids(self, token):
        return self._vocab.get(token, -1)

    def __call__(self, texts, padding=True, return_tensors="pt", add_special_tokens=True):
        batch_size = len(texts)
        return {"input_ids": torch.zeros((batch_size, 1), dtype=torch.long)}

    def _token_for_id(self, token_id: int) -> str:
        for token, mapped_id in self._vocab.items():
            if mapped_id == token_id:
                return token
        raise KeyError(token_id)


class FakeModel:
    def __init__(self) -> None:
        self.device = torch.device("cpu")

    def __call__(self, input_ids):
        batch_size, sequence_length = input_ids.shape
        logits = torch.zeros((batch_size, sequence_length, 6), dtype=torch.float32)
        logits[:, -1, 3] = 10.0
        logits[:, -1, 0] = 9.0
        logits[:, -1, 1] = 8.0
        logits[:, -1, 2] = 7.0
        return SimpleNamespace(logits=logits)


class FakeGuide:
    def accept_many(self, texts):
        return [True for _ in texts]


class GPT2GuidedInterpreterBatchTests(unittest.TestCase):
    def test_allowed_token_whitelist_blocks_multi_character_token(self) -> None:
        interpreter = GPT2GuidedInterpreterBatch(
            model=FakeModel(),
            tokenizer=FakeTokenizer(),
            guide=FakeGuide(),
            allowed_token_strings=("0", "1", "."),
            batch_size=1,
        )

        transitions = interpreter.next([("0", ".")])[0]
        generated_texts = [interpreter.sequence_to_string(state) for state, _ in transitions]

        self.assertIn("0.0", generated_texts)
        self.assertIn("0.1", generated_texts)
        self.assertIn("0..", generated_texts)
        self.assertNotIn("0.01", generated_texts)

    def test_top_k_limits_candidate_count(self) -> None:
        interpreter = GPT2GuidedInterpreterBatch(
            model=FakeModel(),
            tokenizer=FakeTokenizer(),
            guide=FakeGuide(),
            top_k=2,
            batch_size=1,
        )

        transitions = interpreter.next([("0", ".")])[0]

        self.assertEqual(len(transitions), 2)


if __name__ == "__main__":
    unittest.main()
