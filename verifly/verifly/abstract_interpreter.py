from __future__ import annotations

from abc import ABC, abstractmethod

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from verifly.trace import Trace

class AbstractInterpreterInterface(ABC):
    """The proposed algorithm abstracts from any specific language and from different semantic interpretations 
    of a language. We only assume an abstract interpreter function that, given a generic state,
    returns a probability distribution over the set of states.
    
    The abstract interpreter can be modelled by means of two functions: next and lab eval.
    Each instantiation of the algorithm consists in the appropriate
    definition of next and lab eval, depending on the language at hand and its semantics.

    This abstract interpreter interface is thought to work on batchs of states.

    https://arxiv.org/abs/1410.7469
    """

    def __init__(self, batch_size=None):
        """Initialize the abstract interpreter interface with an optional batch size.
        Setting batch_size to None means that the interpreter will not work in batch mode and will process one state at a time."""

        if batch_size is None:
            self._batch_size = 1
        
        self.batch_size = batch_size
        
    @abstractmethod
    def next(self, states:list) -> list:
        """Associates a list of pairs (state, float) to each element of type state.
        
        The list of pairs gives the states, that can be reached in one step 
        from the given state and their one-step transition probability. We require that 
        for each s of type state it holds that 0 < p′ ≤ 1, for all (s′, p′) ∈ next(s) and
        ∑(s′,p′)∈next(s) p′ = 1.

        If the interpreter is not working in batch mode, the input will be a list of one element and the output will be a list of one element.
        
        Args:
            state: A list of states.
        
        Returns:
            A list of list of tuples where each tuple contains a state and its transition probability.
        """
        pass

    @abstractmethod
    def lab_eval(self, state, proposition) -> bool:
        """Returns for each element of type state a boolean value for the given atomic proposition.
        
        Args:
            state: The input state representing an element of type state.
        
        Returns:
            bool: True if the given atomic proposition is satisfied in the given state, False otherwise.
        """
        pass

    @abstractmethod
    def evaluate(self, trace: Trace, model_env: dict, index_env: dict) -> bool:
        """Evaluates the abstract interpreter on a given trace with respect to the provided model and index environments.
        
        Args:
            trace: The input trace representing a sequence of states.
            model_env: A dictionary representing the model environment.
            index_env: A dictionary representing the index environment.
        
        Returns:
            bool: The result of the evaluation based on the abstract interpreter's logic.
        """
        pass

class AbstractInterpreterTransformationInterface(ABC):
    @abstractmethod
    def __init__(self):
        super().__init__()

    @abstractmethod
    def transform(self, interpreter : AbstractInterpreterInterface) -> AbstractInterpreterInterface:
        """Transforms an interpreter into another interpreter according to the specific transformation"""
        pass