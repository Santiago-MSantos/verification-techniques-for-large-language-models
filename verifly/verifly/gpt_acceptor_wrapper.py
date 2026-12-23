from collections.abc import Iterable

import torch

from verifly.abstract_interpreter import AbstractInterpreterInterface
from verifly.automaton import Automaton
from verifly.trace import Trace

class GPT2GuidedInterpreterBatch(AbstractInterpreterInterface):
    """ GPT-2 interpreter for On The Fly model checking with a guiding automaton. 
    This model is optimized for batch processing.

    """
    def __init__(self, 
                 model, 
                 tokenizer, 
                 guide:Automaton, 
                 top_k: int = None, 
                 top_p: int = None, 
                 temperature: float = None, 
                 set_cache: bool = False,
                 prompt_str: str = "",
                 batch_size: int = 1,
                 allowed_token_strings: Iterable[str] | None = None):
        """
        Initialize the GPT-2 interpreter batch with a model, tokenizer, and a guiding finite automaton.

        Args:
            model: The GPT-2 model or dummy model.
            tokenizer: The GPT-2 tokenizer.
            guide: The guiding finite automaton.
            top_k: The number of top-k next tokens to consider. If None, all tokens are considered.
            top_p: The cumulative probability threshold for nucleus sampling. If None, no nucleus filtering is applied.
            temperature: The temperature for scaling the logits. If None, no scaling is applied.
            set_cache: Whether to use a cache to store the next states of the guide. Defaults to False.
            allowed_token_strings: Optional whitelist of tokenizer tokens that may be proposed.
        """

        if not model or not tokenizer or not guide:
            raise ValueError("Model, tokenizer and guide are required")
        
        self.model = model
        self.tokenizer = tokenizer
        self.guide = guide
        self.top_k = top_k
        self.top_p = top_p
        self.temperature = temperature
        self.prompt_str = prompt_str
        self.batch_size = max(1, int(batch_size))
        self._allowed_token_ids = self._build_allowed_token_ids(allowed_token_strings)
        
        self._next_cache = {} if set_cache else None

    @property
    def device(self):
        """Get the device from the model."""
        return self.model.device
    
    def next(self, states: list[tuple]) -> list[list[tuple[tuple, float]]]:
        """
        Compute accepted next-state proposals for a batch of states.

        Args:
            states: A list of states to compute next token probabilities for.

        Returns:
            A list of lists of (state, probability) tuples for each input state.
            The returned states are the LLM proposals accepted by the guide automaton.
        """

        cached_results = {}
        non_cached_states = []

        for state in states:
            if self._next_cache is not None and state in self._next_cache:
                cached_results[state] = self._next_cache[state].copy()
            else:
                non_cached_states.append(state)

        # If all states are cached, return cached results
        if not non_cached_states:
            return [cached_results[state].copy() for state in states]

        input_ids_list = self._tokenize_states(non_cached_states)
        probs = self._get_next_token_probabilities_from_llm(
            input_ids_list,
            temperature=self.temperature,
        )
        allowed_mask = self._apply_sampling_filters(
            probs,
            top_k=self.top_k,
            top_p=self.top_p,
        )

        if self._allowed_token_ids is not None:
            allowed_token_mask = torch.zeros(probs.shape[-1], dtype=torch.bool, device=probs.device)
            allowed_token_mask[list(self._allowed_token_ids)] = True
            allowed_mask = allowed_mask & allowed_token_mask

        candidate_rows: list[tuple[tuple, list[tuple], list[float]]] = []
        candidate_texts: list[str] = []

        for row_idx, state in enumerate(non_cached_states):
            token_ids = torch.nonzero(allowed_mask[row_idx], as_tuple=False).squeeze(-1)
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
                candidate_text = self.sequence_to_string(candidate_state)
                row_candidate_states.append(candidate_state)
                row_probs.append(float(probs[row_idx, token_id].item()))
                candidate_texts.append(candidate_text)

            candidate_rows.append((state, row_candidate_states, row_probs))

        accepted_flags = self.guide.accept_many(candidate_texts)

        results = {}
        offset = 0
        for state, row_candidate_states, row_probs in candidate_rows:
            row_accepted_flags = accepted_flags[offset:offset + len(row_candidate_states)]
            offset += len(row_candidate_states)

            if not row_candidate_states:
                transitions: list[tuple[tuple, float]] = []
            else:
                accepted_pairs = [
                    (candidate_state, prob)
                    for candidate_state, prob, accepted in zip(row_candidate_states, row_probs, row_accepted_flags)
                    if accepted
                ]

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

            results[state] = transitions
            if self._next_cache is not None:
                self._next_cache[state] = transitions.copy()

        del probs, allowed_mask

        final_results = []
        for state in states:
            if state in cached_results:
                final_results.append(cached_results[state].copy())
                continue
            final_results.append(results[state])

        return final_results

    def with_prompt(self, text: str) -> str:
        return f"{self.prompt_str}{text}" if self.prompt_str else text

    def sequence_to_string(self, state: tuple) -> str:
        if not state:
            return ""
        return self.tokenizer.convert_tokens_to_string(list(state))

    def _build_allowed_token_ids(self, allowed_token_strings: Iterable[str] | None) -> frozenset[int] | None:
        if allowed_token_strings is None:
            return None

        vocab = self.tokenizer.get_vocab() if hasattr(self.tokenizer, "get_vocab") else None
        allowed_token_ids: set[int] = set()

        for token_string in allowed_token_strings:
            token_id = None
            if vocab is not None:
                token_id = vocab.get(token_string)
            if token_id is None:
                token_id = self.tokenizer.convert_tokens_to_ids(token_string)

            if isinstance(token_id, int) and token_id >= 0:
                allowed_token_ids.add(int(token_id))

        if not allowed_token_ids:
            raise ValueError("No allowed tokens matched the tokenizer vocabulary")

        return frozenset(allowed_token_ids)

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
        
        # Start with all tokens allowed
        allowed = torch.ones_like(probs, dtype=torch.bool)

        # Apply top-k filter
        if top_k is not None and top_k > 0:
            k = min(top_k, vocab_size)
            topk_probs, topk_indices = torch.topk(probs, k, dim=-1)
            topk_allowed = torch.zeros_like(probs, dtype=torch.bool)
            topk_allowed.scatter_(-1, topk_indices, True)
            allowed = allowed & topk_allowed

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
            
            del sorted_probs, sorted_indices, cumsum_probs, nucleus_mask, topp_allowed

        return allowed

    def _get_next_token_probabilities_from_llm(self, input_ids_list, temperature: float | None = None):
        input_ids_batch = torch.cat(input_ids_list, dim=0)

        with torch.no_grad():
            outputs = self.model(input_ids_batch)
            logits = outputs.logits  # Shape: (batch_size, sequence_length, vocab_size)

        # We only need the logits for the last token (next token prediction)
        next_token_logits = logits[:, -1, :]  # Shape: (batch_size, vocab_size)
        if temperature is not None and temperature > 0 and temperature != 1.0:
            next_token_logits = next_token_logits / temperature
        probs = torch.softmax(next_token_logits, dim=-1)
        return probs
    
    def _tokenize_states(self, states):
        """
        Tokenize a batch of states using the tokenizer's standard batch encoding.
        Converts each state to a string, prepends the prompt if present, and
        uses the tokenizer normally.
        """
        if not states:
            return []

        texts = [self.with_prompt(self.sequence_to_string(state)) for state in states]

        processed_texts = []
        for text in texts:
            if not text or text.strip() == "":
                if self.tokenizer.bos_token:
                    processed_texts.append(self.tokenizer.bos_token)
                else:
                    processed_texts.append(self.tokenizer.eos_token)
            else:
                processed_texts.append(text)

        encoded = self.tokenizer(
            processed_texts,
            padding=True,
            return_tensors="pt",
            add_special_tokens=True,
        )

        input_ids_batch = encoded["input_ids"].to(self.device)
        return [input_ids_batch[index].unsqueeze(0) for index in range(input_ids_batch.shape[0])]
        
    def lab_eval(self, state, proposition):
        """
        Evaluate an atomic proposition on a state. 
        
        As implemented it only check if the proposition label is in the state,
        which means that at some point a transition was done by a symbol that is equal to the proposition label.

        For more complex checks, this function needs to be extended.
        """

        if not state: return False
        return proposition.label in state
    
    def get_start_state(self) -> tuple:
        """
        Get the start state of the model for using as the initial state in the model checking process.

        """
        # Looks like a pretty stupid method but given the potentially confusing way we represent states, 
        # this should help to easily obtain the starting state for those unfamiliar with the code.
        return () # Empty state

    def evaluate(self, trace: Trace, model_env: dict, index_env: dict) -> bool:
        """
        AbstractInterpreterInterface requires all models to have a way of evaluating a trace.
        Placeholder implementation
        """
        return True
    