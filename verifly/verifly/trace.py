from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from verifly.abstract_interpreter import AbstractInterpreterInterface

class Trace:
    """Represents a trace in TLM, that is, sequences of (model, words)."""
    def __init__(self, trace: list[(AbstractInterpreterInterface, str)]):
        self.trace = trace

