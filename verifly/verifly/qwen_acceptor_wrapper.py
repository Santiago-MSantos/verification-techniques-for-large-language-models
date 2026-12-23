from collections.abc import Iterable
import torch

from verifly.abstract_interpreter import AbstractInterpreterInterface
from verifly.trace import Trace

class QwenAcceptorWrapper(AbstractInterpreterInterface):
    """Qwen acceptor wrapper that also implements the AbstractInterpreterInterface.
    Uses string-based tokenization with batch processing and a prebuilt chat prefix.
    Compatible with the `OnTheFlyChecker` interpreter contract: provides `next()`
    which returns next-state proposals with probabilities.
    """
    
    def __init__(
        self,
        guide,
        alphabet,
        model,
        tokenizer,
        prompt: str,
        topk=None,
        topp=None,
        temperature=None,
        check_is_defined=True,
        debug=False,
        batch_size=32,
        check_eos: bool = True,
        allowed_token_strings: Iterable[str] | None = None,
    ):
        self.guide = guide
        self.model = model
        self.tokenizer = tokenizer
        self._alphabet = alphabet
        self._prompt = prompt
        self._topk = topk
        self._topp = topp
        self._temperature = temperature if temperature is not None else 1.0
        self._check_is_defined = check_is_defined
        self._debug = debug
        self._batch_size = batch_size
        allowed_token_strings = tuple(allowed_token_strings) if allowed_token_strings is not None else None
        self._log_debug(
            "init",
            guide_type=type(guide).__name__ if guide is not None else None,
            model_type=type(model).__name__ if model is not None else None,
            tokenizer_type=type(tokenizer).__name__ if tokenizer is not None else None,
            prompt=self._prompt,
            topk=self._topk,
            topp=self._topp,
            temperature=self._temperature,
            batch_size=self._batch_size,
            check_eos=check_eos,
            allowed_token_count=(len(allowed_token_strings) if allowed_token_strings is not None else None),
        )
        self._chat_prefix_input_ids = self._build_chat_prefix_input_ids()
        self._chat_prefix_len = self._chat_prefix_input_ids.shape[0]
        self._check_eos = check_eos
        self._allowed_token_ids = self._build_allowed_token_ids(allowed_token_strings)
        self.batch_size = self._batch_size

    def _log_debug(self, event: str, **payload) -> None:
        if not self._debug:
            return

        parts = [f"[QwenAcceptorWrapper:{event}]"]
        for key, value in payload.items():
            parts.append(f"{key}={value!r}")
        print(" ".join(parts))

    def _build_chat_prefix_input_ids(self) -> torch.Tensor:
        """Pre-tokenize the static chat template + prompt once."""
        prompt_content = self._prompt if self._prompt is not None else ""
        self._log_debug(
            "build_chat_prefix:start",
            prompt_content=prompt_content,
            prompt_type=type(prompt_content).__name__,
        )

        # Some tokenizers provide `apply_chat_template` which may return different
        # types depending on version: a torch.Tensor, a list of ints, a dict
        # (e.g., with 'input_ids'), or sometimes a raw string. Normalize all of
        # these into a 1-D torch.LongTensor of token ids.
        prefix_input_ids = None
        try:
            prefix_input_ids = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_content}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_tensors="pt",
            )
            self._log_debug(
                "build_chat_prefix:apply_chat_template_success",
                result_type=type(prefix_input_ids).__name__,
                result_repr=repr(prefix_input_ids)[:500],
            )
        except Exception:
            # Fall back to tokenizing the prompt content directly
            prefix_input_ids = None
            self._log_debug("build_chat_prefix:apply_chat_template_failed")

        def _as_long_tensor(value) -> torch.Tensor | None:
            if isinstance(value, torch.Tensor):
                self._log_debug(
                    "build_chat_prefix:normalize_tensor",
                    tensor_shape=tuple(value.shape),
                    tensor_dtype=str(value.dtype),
                )
                return value.squeeze(0).to(dtype=torch.long)

            if isinstance(value, str):
                self._log_debug(
                    "build_chat_prefix:normalize_str",
                    value_preview=value[:500],
                    value_length=len(value),
                )
                encoded = self.tokenizer(
                    value,
                    add_special_tokens=False,
                    return_tensors="pt",
                )
                ids = encoded.get("input_ids")
                self._log_debug(
                    "build_chat_prefix:encoded_str",
                    encoded_type=type(ids).__name__,
                    encoded_repr=repr(ids)[:500],
                )
                if isinstance(ids, torch.Tensor):
                    return ids.squeeze(0).to(dtype=torch.long)
                if isinstance(ids, (list, tuple)) and all(isinstance(item, int) for item in ids):
                    return torch.tensor(ids, dtype=torch.long)
                return None

            if isinstance(value, dict):
                self._log_debug(
                    "build_chat_prefix:normalize_dict",
                    keys=list(value.keys()),
                    dict_repr=repr(value)[:500],
                )
                ids = value.get("input_ids")
                if ids is not None:
                    return _as_long_tensor(ids)
                return None

            if isinstance(value, (list, tuple)):
                self._log_debug(
                    "build_chat_prefix:normalize_sequence",
                    sequence_type=type(value).__name__,
                    sequence_length=len(value),
                    element_types=sorted({type(item).__name__ for item in value}),
                    sequence_preview=repr(value[:20]) if len(value) > 20 else repr(value),
                )
                if not value:
                    return torch.empty(0, dtype=torch.long)

                if all(isinstance(item, int) for item in value):
                    return torch.tensor(value, dtype=torch.long)

                if all(isinstance(item, str) for item in value):
                    converted_ids: list[int] = []
                    for token in value:
                        token_id = self.tokenizer.convert_tokens_to_ids(token)
                        self._log_debug(
                            "build_chat_prefix:convert_token",
                            token=token,
                            token_id=token_id,
                        )
                        if isinstance(token_id, int) and token_id >= 0:
                            converted_ids.append(int(token_id))
                        else:
                            return None
                    return torch.tensor(converted_ids, dtype=torch.long)

                return None

            return None

        normalized = _as_long_tensor(prefix_input_ids)
        if normalized is not None:
            self._log_debug(
                "build_chat_prefix:normalized_success",
                normalized_shape=tuple(normalized.shape),
                normalized_dtype=str(normalized.dtype),
                normalized_preview=normalized[:20].tolist(),
            )
            return normalized

        # Fallback: tokenize the raw prompt content directly.
        self._log_debug("build_chat_prefix:fallback_prompt_tokenize")
        encoded = self.tokenizer(
            prompt_content,
            add_special_tokens=False,
            return_tensors="pt",
        )
        ids = encoded.get("input_ids")
        self._log_debug(
            "build_chat_prefix:fallback_encoded",
            encoded_type=type(ids).__name__,
            encoded_repr=repr(ids)[:500],
        )
        if isinstance(ids, torch.Tensor):
            return ids.squeeze(0).to(dtype=torch.long)
        if isinstance(ids, (list, tuple)) and all(isinstance(item, int) for item in ids):
            return torch.tensor(ids, dtype=torch.long)

        raise TypeError(
            f"Could not normalize chat prefix input ids from type {type(prefix_input_ids)!r}"
        )

    

    # --- AbstractInterpreterInterface compatibility ---
    @property
    def device(self):
        return self.model.device

    def with_prompt(self, text: str) -> str:
        return (self._prompt + text) if self._prompt is not None else text

    def _build_allowed_token_ids(self, allowed_token_strings: Iterable[str] | None) -> frozenset[int] | None:
        if allowed_token_strings is None:
            self._log_debug("build_allowed_token_ids:none")
            return None

        allowed_token_strings = tuple(allowed_token_strings)

        vocab = None
        try:
            vocab = self.tokenizer.get_vocab() if hasattr(self.tokenizer, "get_vocab") else None
        except Exception:
            vocab = None
        self._log_debug(
            "build_allowed_token_ids:start",
            allowed_token_count=len(allowed_token_strings),
            vocab_available=vocab is not None,
        )

        allowed_token_ids: set[int] = set()
        for token_string in allowed_token_strings:
            token_id = None
            if vocab is not None:
                token_id = vocab.get(token_string)
            if token_id is None:
                try:
                    token_id = self.tokenizer.convert_tokens_to_ids(token_string)
                except Exception:
                    token_id = None

            self._log_debug(
                "build_allowed_token_ids:token",
                token_string=token_string,
                token_id=token_id,
            )

            if isinstance(token_id, int) and token_id >= 0:
                allowed_token_ids.add(int(token_id))

        if not allowed_token_ids:
            self._log_debug("build_allowed_token_ids:empty_result")
            return None

        self._log_debug(
            "build_allowed_token_ids:success",
            allowed_token_ids=sorted(allowed_token_ids),
        )
        return frozenset(allowed_token_ids)

    def sequence_to_string_from_tuple(self, state: tuple) -> str:
        if not state:
            self._log_debug("sequence_to_string_from_tuple:empty_state")
            return ""
        # states are tuples of token-strings; join and decode to readable text
        try:
            result = self.tokenizer.convert_tokens_to_string(list(state))
            self._log_debug(
                "sequence_to_string_from_tuple:success",
                state=state,
                result=result,
            )
            return result
        except Exception:
            result = "".join(state)
            self._log_debug(
                "sequence_to_string_from_tuple:fallback_join",
                state=state,
                result=result,
            )
            return result

    def get_start_state(self) -> tuple:
        return ()

    def lab_eval(self, state, proposition):
        if not state:
            return False
        return proposition.label in state

    def _tokenize_states_for_next(self, states: list[tuple]):
        """Tokenize a list of tuple-states and return input tensors suitable for next-token logits.

        Uses the chat prefix and tokenizes states without adding special tokens for the state portion.
        Returns a list of tensors (one per state) shaped [1, T].
        """
        if not states:
            self._log_debug("tokenize_states_for_next:empty")
            return []

        prefix_ids = self._chat_prefix_input_ids.tolist()
        texts = [self.sequence_to_string_from_tuple(state) for state in states]
        self._log_debug(
            "tokenize_states_for_next:start",
            state_count=len(states),
            prefix_len=len(prefix_ids),
            texts=texts,
            texts_preview=[text[:100] for text in texts],
        )
        encoded = self.tokenizer(texts, add_special_tokens=False)
        self._log_debug(
            "tokenize_states_for_next:encoded",
            encoded_keys=list(encoded.keys()) if hasattr(encoded, "keys") else None,
            input_ids_type=type(encoded.get("input_ids") if hasattr(encoded, "get") else None).__name__,
            input_ids_preview=repr(encoded.get("input_ids") if hasattr(encoded, "get") else None)[:500],
        )
        all_input_ids = [prefix_ids + ids for ids in encoded["input_ids"]]
        self._log_debug(
            "tokenize_states_for_next:combined_ids",
            combined_lengths=[len(ids) for ids in all_input_ids],
            first_combined_preview=all_input_ids[0][:50] if all_input_ids else [],
        )
        padded = self.tokenizer.pad({"input_ids": all_input_ids}, padding=True, return_tensors="pt").to(self.device)
        input_ids_batch = padded["input_ids"]
        self._log_debug(
            "tokenize_states_for_next:padded",
            batch_shape=tuple(input_ids_batch.shape),
            device=str(input_ids_batch.device),
        )
        return [input_ids_batch[index].unsqueeze(0) for index in range(input_ids_batch.shape[0])]

    def _get_next_token_probabilities_from_llm(self, input_ids_list, temperature: float | None = None):
        if not input_ids_list:
            self._log_debug("get_next_token_probabilities_from_llm:empty_input")
            return torch.empty(0, dtype=torch.float32, device=self.device)

        input_ids_batch = torch.cat(input_ids_list, dim=0)
        self._log_debug(
            "get_next_token_probabilities_from_llm:input",
            batch_shape=tuple(input_ids_batch.shape),
            batch_device=str(input_ids_batch.device),
            temperature=temperature,
        )
        with torch.no_grad():
            outputs = self.model(input_ids_batch)
            logits = outputs.logits

        self._log_debug(
            "get_next_token_probabilities_from_llm:logits",
            logits_shape=tuple(logits.shape),
            logits_dtype=str(logits.dtype),
        )

        next_token_logits = logits[:, -1, :]
        if temperature is not None and temperature > 0 and temperature != 1.0:
            next_token_logits = next_token_logits / temperature
        probs = torch.softmax(next_token_logits, dim=-1)
        self._log_debug(
            "get_next_token_probabilities_from_llm:probs",
            probs_shape=tuple(probs.shape),
            probs_row_sums=probs.sum(dim=-1).detach().cpu().tolist() if probs.numel() else [],
        )
        return probs

    def next(self, states: list[tuple]) -> list[list[tuple[tuple, float]]]:
        """Compute accepted next-state proposals for a batch of tuple-states, similar to GPT2 wrapper."""
        if not states:
            self._log_debug("next:empty_states")
            return []

        cached_results = {}
        non_cached_states = []
        # Qwen wrapper currently does not implement a per-state cache; keep structure for parity
        for state in states:
            non_cached_states.append(state)

        self._log_debug(
            "next:start",
            state_count=len(states),
            non_cached_state_count=len(non_cached_states),
            states=states,
        )

        if not non_cached_states:
            self._log_debug("next:all_cached")
            return [cached_results[state].copy() for state in states]

        input_ids_list = self._tokenize_states_for_next(non_cached_states)
        self._log_debug(
            "next:tokenized",
            input_count=len(input_ids_list),
            input_shapes=[tuple(t.shape) for t in input_ids_list],
        )
        probs = self._get_next_token_probabilities_from_llm(input_ids_list, temperature=self._temperature)
        self._log_debug(
            "next:probs_received",
            probs_shape=tuple(probs.shape),
            probs_row_count=probs.shape[0] if probs.ndim > 0 else 0,
        )
        allowed_mask = self._apply_sampling_filters(probs, top_k=self._topk, top_p=self._topp)
        self._log_debug(
            "next:allowed_after_sampling",
            allowed_mask_shape=tuple(allowed_mask.shape),
            allowed_counts=allowed_mask.sum(dim=-1).detach().cpu().tolist() if allowed_mask.numel() else [],
        )

        if self._allowed_token_ids is not None:
            allowed_token_mask = torch.zeros(probs.shape[-1], dtype=torch.bool, device=probs.device)
            allowed_token_mask[list(self._allowed_token_ids)] = True
            allowed_mask = allowed_mask & allowed_token_mask
            self._log_debug(
                "next:allowed_after_token_whitelist",
                allowed_token_count=len(self._allowed_token_ids),
                allowed_counts=allowed_mask.sum(dim=-1).detach().cpu().tolist() if allowed_mask.numel() else [],
            )

        candidate_rows: list[tuple[tuple, list[tuple], list[float]]] = []
        candidate_texts: list[str] = []

        for row_idx, state in enumerate(non_cached_states):
            token_ids = torch.nonzero(allowed_mask[row_idx], as_tuple=False).squeeze(-1)
            self._log_debug(
                "next:row_candidates",
                row_idx=row_idx,
                state=state,
                token_count=int(token_ids.numel()),
                token_ids_preview=token_ids.detach().cpu().tolist()[:50] if token_ids.numel() else [],
            )
            if token_ids.numel() == 0:
                candidate_rows.append((state, [], []))
                continue

            token_ids_cpu = token_ids.detach().cpu().tolist()
            token_strings = self.tokenizer.convert_ids_to_tokens(token_ids_cpu)
            if isinstance(token_strings, str):
                token_strings = [token_strings]

            row_candidate_states: list[tuple] = []
            row_probs: list[float] = []
            for token_id, token_string in zip(token_ids_cpu, token_strings):
                candidate_state = state + (token_string,)
                candidate_text = self.sequence_to_string_from_tuple(candidate_state)
                row_candidate_states.append(candidate_state)
                row_probs.append(float(probs[row_idx, token_id].item()))
                candidate_texts.append(candidate_text)
                self._log_debug(
                    "next:candidate",
                    parent_state=state,
                    token_id=token_id,
                    token_string=token_string,
                    candidate_state=candidate_state,
                    candidate_text=candidate_text,
                    candidate_prob=float(probs[row_idx, token_id].item()),
                )

            candidate_rows.append((state, row_candidate_states, row_probs))

        accepted_flags = self.guide.accept_many(candidate_texts) if self.guide is not None else [True] * len(candidate_texts)
        self._log_debug(
            "next:guide_results",
            candidate_text_count=len(candidate_texts),
            accepted_count=sum(1 for flag in accepted_flags if flag),
            accepted_flags=accepted_flags,
            candidate_texts=candidate_texts,
        )

        results = {}
        offset = 0
        for state, row_candidate_states, row_probs in candidate_rows:
            row_accepted_flags = accepted_flags[offset:offset + len(row_candidate_states)]
            offset += len(row_candidate_states)
            self._log_debug(
                "next:row_filtering",
                state=state,
                row_candidate_count=len(row_candidate_states),
                row_probs=row_probs,
                row_accepted_flags=row_accepted_flags,
            )

            if not row_candidate_states:
                transitions: list[tuple[tuple, float]] = []
            else:
                accepted_pairs = [
                    (candidate_state, prob)
                    for candidate_state, prob, accepted in zip(row_candidate_states, row_probs, row_accepted_flags)
                    if accepted
                ]

                self._log_debug(
                    "next:accepted_pairs",
                    state=state,
                    accepted_pairs=accepted_pairs,
                )

                if not accepted_pairs:
                    transitions = []
                else:
                    prob_sum = sum(prob for _, prob in accepted_pairs)
                    if prob_sum <= 0.0:
                        transitions = []
                    else:
                        transitions = [
                            (candidate_state, prob / prob_sum)
                            for candidate_state, prob in accepted_pairs
                        ]

            self._log_debug(
                "next:row_transitions",
                state=state,
                transitions=transitions,
            )

            results[state] = transitions

        final_results = []
        for state in states:
            final_results.append(results.get(state, []))

        self._log_debug(
            "next:final_results",
            final_results=final_results,
        )

        return final_results
    def _apply_sampling_filters(
            self,
            probs: torch.Tensor,
            top_k: int | None = None,
            top_p: float | None = None,
    ) -> torch.Tensor:
        """
        Apply top-k and/or top-p filtering to probability distributions.
        Returns a boolean mask indicating which tokens are allowed.

        Args:
            probs: Tensor [..., V] probability distributions
            top_k: Optional top-k threshold
            top_p: Optional top-p (nucleus) threshold

        Returns:
            torch.Tensor: Boolean mask [..., V] where True = token is allowed
        """
        original_shape = probs.shape
        vocab_size = original_shape[-1]

        self._log_debug(
            "apply_sampling_filters:start",
            probs_shape=tuple(probs.shape),
            vocab_size=vocab_size,
            top_k=top_k,
            top_p=top_p,
        )
        
        # Start with all tokens allowed
        allowed = torch.ones_like(probs, dtype=torch.bool)

        # Apply top-k filter
        if top_k is not None and top_k > 0:
            k = min(top_k, vocab_size)
            topk_probs, topk_indices = torch.topk(probs, k, dim=-1)
            cutoff_k = topk_probs[..., -1:]  # [..., 1]
            allowed = allowed & (probs >= cutoff_k)
            self._log_debug(
                "apply_sampling_filters:top_k",
                k=k,
                cutoff=cutoff_k.detach().cpu().tolist() if cutoff_k.numel() else [],
                allowed_counts=allowed.sum(dim=-1).detach().cpu().tolist() if allowed.numel() else [],
            )

        # Apply top-p (nucleus) filter
        if top_p is not None and 0.0 < top_p < 1.0:
            # If top_k was applied, only work with those k candidates (already sorted from topk)
            if top_k is not None and top_k > 0:
                # Reuse topk results - already sorted in descending order
                sorted_probs = topk_probs
                sorted_indices = topk_indices
            else:
                sorted_probs, sorted_indices = torch.sort(probs, dim=-1, descending=True)
            
            # Compute cumulative probabilities
            cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
            
            # Create mask for nucleus (tokens to keep)
            nucleus_mask = cumsum_probs <= top_p
            nucleus_mask[..., 0] = True  # Always include top token
            
            # Map back to original token order
            topp_allowed = torch.zeros_like(probs, dtype=torch.bool)
            topp_allowed.scatter_(-1, sorted_indices, nucleus_mask)
            
            allowed = allowed & topp_allowed
            self._log_debug(
                "apply_sampling_filters:top_p",
                nucleus_counts=topp_allowed.sum(dim=-1).detach().cpu().tolist() if topp_allowed.numel() else [],
                allowed_counts=allowed.sum(dim=-1).detach().cpu().tolist() if allowed.numel() else [],
            )
            
            del sorted_probs, sorted_indices, cumsum_probs, nucleus_mask, topp_allowed

        self._log_debug(
            "apply_sampling_filters:done",
            allowed_counts=allowed.sum(dim=-1).detach().cpu().tolist() if allowed.numel() else [],
        )

        return allowed

    def evaluate(self, trace: Trace, model_env: dict, index_env: dict) -> bool:
        """
        AbstractInterpreterInterface requires all models to have a way of evaluating a trace.
        Placeholder implementation
        """
        return True
