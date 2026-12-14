from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any, TypeVar
import numpy as np


State = TypeVar("State")
Symbol = TypeVar("Symbol")


def _unique_preserving_order(values: Iterable[Any]) -> tuple[Any, ...]:
    seen: set[Any] = set()
    ordered_values: list[Any] = []
    for value in values:
        if value in seen:
            raise ValueError(f"Duplicate value in automaton definition: {value!r}")
        seen.add(value)
        ordered_values.append(value)
    return tuple(ordered_values)


def _normalize_transition_value(value: Any) -> tuple[Any, float]:
    if isinstance(value, tuple) and len(value) == 2:
        next_state, weight = value
        return next_state, float(weight)
    return value, 1.0


class Automaton:
    def __init__(
        self,
        states: Iterable[State],
        vocabulary: Iterable[Symbol],
        transition_function: Mapping[State, Mapping[Symbol, Any]] | Callable[[State, Symbol], Any],
        start_state: State,
        accepting_states: Iterable[State],
    ) -> None:
        self.states = _unique_preserving_order(states)
        self.vocabulary = _unique_preserving_order(vocabulary)
        self.alphabet = self.vocabulary
        self.start_state = start_state
        self.accepting_states = frozenset(accepting_states)

        self._state_to_index = {state: index for index, state in enumerate(self.states)}
        self._symbol_to_index = {symbol: index for index, symbol in enumerate(self.vocabulary)}

        if self.start_state not in self._state_to_index:
            raise ValueError(f"Start state is not part of the automaton state set: {self.start_state!r}")

        missing_accepting = self.accepting_states.difference(self._state_to_index)
        if missing_accepting:
            raise ValueError(f"Accepting states are not part of the automaton state set: {tuple(missing_accepting)!r}")

        next_state_table: list[list[int]] = []
        weight_table: list[list[float]] = []

        for state in self.states:
            next_state_row: list[int] = []
            weight_row: list[float] = []
            for symbol in self.vocabulary:
                if callable(transition_function):
                    raw_value = transition_function(state, symbol)
                else:
                    try:
                        raw_value = transition_function[state][symbol]
                    except KeyError as error:
                        raise ValueError(
                            f"Missing transition for state={state!r}, symbol={symbol!r}"
                        ) from error

                next_state, weight = _normalize_transition_value(raw_value)
                if next_state not in self._state_to_index:
                    raise ValueError(
                        f"Transition points to unknown state {next_state!r} from state={state!r}, symbol={symbol!r}"
                    )
                next_state_row.append(self._state_to_index[next_state])
                weight_row.append(weight)

            next_state_table.append(next_state_row)
            weight_table.append(weight_row)

        if np is not None:
            self._next_state_table = np.asarray(next_state_table, dtype=np.int64)
            self._weight_table = np.asarray(weight_table, dtype=np.float64)
            self._accepting_mask = np.asarray([state in self.accepting_states for state in self.states], dtype=bool)
        else:
            self._next_state_table = next_state_table
            self._weight_table = weight_table
            self._accepting_mask = [state in self.accepting_states for state in self.states]

    def _encode_text(self, text: str) -> list[int]:
        encoded: list[int] = []
        for symbol in text:
            try:
                encoded.append(self._symbol_to_index[symbol])
            except KeyError as error:
                raise ValueError(f"Symbol {symbol!r} is not part of the automaton vocabulary") from error
        return encoded

    def run(self, text: str) -> tuple[State, float]:
        current_state_index = self._state_to_index[self.start_state]
        total_weight = 1.0

        for symbol_index in self._encode_text(text):
            total_weight *= self._weight_table[current_state_index][symbol_index]
            current_state_index = self._next_state_table[current_state_index][symbol_index]

        return self.states[current_state_index], total_weight

    def accept(self, text: str) -> bool:
        final_state, _ = self.run(text)
        return final_state in self.accepting_states

    def run_many(self, texts: Iterable[str]) -> list[tuple[State, float]]:
        items = list(texts)
        if not items:
            return []

        if np is None:
            return [self.run(text) for text in items]

        lengths = np.fromiter((len(text) for text in items), dtype=np.int64, count=len(items))
        max_length = int(lengths.max(initial=0))

        current_state_indices = np.full(len(items), self._state_to_index[self.start_state], dtype=np.int64)
        total_weights = np.ones(len(items), dtype=np.float64)

        if max_length == 0:
            return [(self.states[index], float(weight)) for index, weight in zip(current_state_indices, total_weights, strict=False)]

        encoded_texts = np.full((len(items), max_length), -1, dtype=np.int64)
        for row_index, text in enumerate(items):
            encoded_texts[row_index, : len(text)] = self._encode_text(text)

        for step_index in range(max_length):
            active_rows = lengths > step_index
            if not active_rows.any():
                break

            active_state_indices = current_state_indices[active_rows]
            active_symbol_indices = encoded_texts[active_rows, step_index]
            total_weights[active_rows] *= self._weight_table[active_state_indices, active_symbol_indices]
            current_state_indices[active_rows] = self._next_state_table[active_state_indices, active_symbol_indices]

        return [
            (self.states[state_index], float(weight))
            for state_index, weight in zip(current_state_indices, total_weights, strict=False)
        ]

    def accept_many(self, texts: Iterable[str]) -> list[bool]:
        items = list(texts)
        if not items:
            return []

        if np is None:
            return [self.accept(text) for text in items]

        lengths = np.fromiter((len(text) for text in items), dtype=np.int64, count=len(items))
        max_length = int(lengths.max(initial=0))

        current_state_indices = np.full(len(items), self._state_to_index[self.start_state], dtype=np.int64)

        if max_length != 0:
            encoded_texts = np.full((len(items), max_length), -1, dtype=np.int64)
            for row_index, text in enumerate(items):
                encoded_texts[row_index, : len(text)] = self._encode_text(text)

            for step_index in range(max_length):
                active_rows = lengths > step_index
                if not active_rows.any():
                    break

                active_state_indices = current_state_indices[active_rows]
                active_symbol_indices = encoded_texts[active_rows, step_index]
                current_state_indices[active_rows] = self._next_state_table[active_state_indices, active_symbol_indices]

        return [bool(self._accepting_mask[state_index]) for state_index in current_state_indices]

    def __repr__(self) -> str:
        return (
            "Automaton("
            f"states={self.states!r}, vocabulary={self.vocabulary!r}, "
            f"start_state={self.start_state!r}, accepting_states={tuple(self.accepting_states)!r}"
            ")"
        )