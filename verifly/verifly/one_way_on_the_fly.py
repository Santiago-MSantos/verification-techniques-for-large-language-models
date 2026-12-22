from verifly.tlm import AtomicProposition, Negation, BoundedUntil, Next, TLM_TRUE, TLM_FALSE, Disjunction, Conjunction, Implication
from verifly.property_specification import PropertySpecification

from verifly.abstract_interpreter import AbstractInterpreterInterface


class OnTheFlyChecker:
    def __init__(self, interpreter, debug: bool = False):
        """On-the-fly checker that adapts to batch-capable interpreters. Batch size is defined by the interpreter's batch_size attribute."""

        self.interpreter = interpreter
        self.debug = debug

    def check_property_specification(self, state, property_spec, k=None, return_yes_states: bool = False, return_unknown_states: bool = False, return_no_states: bool = False):
        """Check the property specification up to bound k.

        If `return_yes_states` is True the method returns a tuple
        (total_probability, yes_states) where yes_states is a list of
        (state, probability) pairs for states labeled YES. When False
        the method preserves the original behaviour and returns only
        the total_probability (float).
        
        If `return_unknown_states` is True (requires `return_yes_states=True`),
        the method returns (total_probability, yes_states, unknown_states).

        If `return_no_states` is True (requires `return_yes_states=True`),
        the method returns (total_probability, no_states, unknown_states, yes_states).
        """
        if k is None:
            k = getattr(property_spec, 'k', 10)

        return self._check_bounded_core(
            state=state,
            k=k,
            property_spec=property_spec,
            return_yes_states=return_yes_states,
            return_unknown_states=return_unknown_states,
            return_no_states=return_no_states,
        )
    
    def createBUStructureFromPropertySpec(self, state, property_spec, k, **kwargs):
        label = property_spec.label_state(state, **kwargs)
        return BURecord(state=state, prob_from_root=1.0, label=label)

    def _check_bounded_core(self, state, k, property_spec, return_yes_states: bool = False, return_unknown_states: bool = False, return_no_states: bool = False):
        index_env : dict = {}
        model_env : dict = {}
    
        root = self.createBUStructureFromPropertySpec(state, property_spec, k, index_env=index_env, model_env=model_env)

        # Dictionary to accumulate probability mass for YES and UNKNOWN-labeled states
        no_probs: dict = {}
        yes_probs: dict = {}
        unknown_probs: dict = {}

        if self.debug:
            print(f"Initial state: {state}")
            print(f"Initial BURecord: {root}")

        if root.label == "YES":
            if return_yes_states:
                if return_no_states:
                    if return_unknown_states:
                        return 1.0, [], [], [(state, 1.0)]
                    return 1.0, [], [(state, 1.0)]
                if return_unknown_states:
                    return 1.0, [(state, 1.0)], []
                return 1.0, [(state, 1.0)]
            return 1.0
        if root.label == "NO":
            if return_yes_states:
                if return_no_states:
                    if return_unknown_states:
                        return 0.0, [(state, 1.0)], [], []
                    return 0.0, [(state, 1.0)], []
                if return_unknown_states:
                    return 0.0, [], []
                return 0.0, []
            return 0.0

        to_expand = {state: 1.0}
        total_probability = 0.0

        for _ in range(k):
            if not to_expand:
                break

            states_to_process = list(to_expand.items())
            to_expand = {}

            batch_size = self.interpreter.batch_size

            for i in range(0, len(states_to_process), batch_size):
                batch_items = states_to_process[i:i + batch_size]
                batch_states = [s for s, _ in batch_items]
                batch_results = self.interpreter.next(batch_states)

                if self.debug:
                    print(f"Processing batch of states: {batch_states}")
                    print(f"Batch results: {batch_results}")

                # Process the results for each state in the batch
                for (parent_state, parent_prob), lst in zip(batch_items, batch_results):
                    for (s, p) in lst:
                        pr = parent_prob * p
                        r_prime = self.createBUStructureFromPropertySpec(s, property_spec, k, index_env=index_env, model_env=model_env)
                        if self.debug:
                            print(f"Processing state: {s} with probability {p}")
                            print(f"BURecord for state {s}: {r_prime}")
                        if r_prime.label == "YES":
                            total_probability += pr
                            if return_yes_states:
                                yes_probs[s] = yes_probs.get(s, 0.0) + pr
                        elif r_prime.label == "NO":
                            if return_no_states:
                                no_probs[s] = no_probs.get(s, 0.0) + pr
                        elif r_prime.label == "UNKNOWN":
                            if return_unknown_states:
                                unknown_probs[s] = unknown_probs.get(s, 0.0) + pr
                            to_expand[s] = to_expand.get(s, 0.0) + pr

        if return_yes_states:
            # Return list of (state, prob) pairs
            no_list = list(no_probs.items())
            yes_list = list(yes_probs.items())
            if return_unknown_states:
                unknown_list = list(unknown_probs.items())
                if return_no_states:
                    return total_probability, no_list, unknown_list, yes_list
                return total_probability, yes_list, unknown_list
            if return_no_states:
                return total_probability, no_list, yes_list
            return total_probability, yes_list

        return total_probability

class BURecord:
    def __init__(self, state, prob_from_root, label):
        self.state = state
        self.prob_from_root = prob_from_root
        self.label = label

    def __str__(self):
        return f"BURecord(state={self.state}, p={self.prob_from_root}, label={self.label})"
    
    def __repr__(self):
        return str(self)