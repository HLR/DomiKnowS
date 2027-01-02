"""Joint HMM inference over a finite DFA and an infinite-word monitor."""
from __future__ import annotations

from collections import deque
import math
from typing import NamedTuple

from ..buchi import BuchiAutomaton
from ..dfa.core import DFA, State
from .hmm_dfa_decoder import HMMDFADecoder
from .hmm_utils import hmm_forward_update


class ActionPath(NamedTuple):
    """A search branch. The label prefix and action history have different clocks."""
    score: float
    actions: tuple
    prefix: tuple
    dfa: State
    monitor: State
    visited: frozenset
    belief: object
    duties: tuple


class DFABuchiState(NamedTuple):
    dfa_state: State
    buchi_states: frozenset[State]


def _joint_dfa(dfa, buchi, eos, loop, limit):
    """Determinize only subsets reached together with a domain state.

    One label path has one HMM score even if many Büchi runs witness it.
    A fixed tail constrains stopping, not every intermediate prefix.
    """
    if type(limit) is not int or limit < 1:
        raise ValueError("max_product_states must be a positive integer")
    finals = buchi.live_states(loop=loop)
    live = finals if loop is None else buchi._productive_states(finals)
    start = DFABuchiState(dfa.start_state, live.intersection([buchi.start_state]))
    states, edges, accepting = {start}, {}, set()
    pending = deque([start])
    while pending:
        source = pending.popleft()
        q, active = source
        if not active or q in getattr(dfa, "dead_states", ()):
            continue
        if dfa.is_accepting(q) and not active.isdisjoint(finals):
            accepting.add(source)
        for label in dfa.alphabet:
            dest = dfa.step(q, label)
            if dest is None:
                continue
            # EOS is a generation delimiter unless explicitly monitored.
            following = (active if label == eos and eos not in buchi.alphabet
                         else buchi._advance(active, label) & live)
            if not following:
                continue
            target = DFABuchiState(dest, following)
            if target not in states:
                if len(states) >= limit:
                    raise ValueError("Joint DFA × Büchi product exceeds max_product_states")
                states.add(target)
                pending.append(target)
            edges[source, label] = target
    # Unbounded allowed_tokens uses the dead-state hint. A domain state and
    # a Büchi subset may each be live without a common completion.
    predecessors = {}
    for (source, _), target in edges.items():
        predecessors.setdefault(target, set()).add(source)
    productive = set(accepting)
    pending.extend(accepting)
    while pending:
        for source in predecessors.get(pending.popleft(), ()):
            if source not in productive:
                productive.add(source)
                pending.append(source)
    return DFA(frozenset(states), frozenset(dfa.alphabet), edges, start, frozenset(accepting),
               dead_states=frozenset(states - productive))


class HMMDFABuchiDecoder(HMMDFADecoder):
    """Decode finite compact labels with a DFA and Büchi continuation test.

    The HMM scores the emitted prefix (including EOS). Only the Büchi
    automaton reads the optional infinite tail. Its alphabet uses label IDs.
    """

    strict_hmm_support = True

    @staticmethod
    def predict_action(hmm, belief, action):
        """One emission and one hidden transition per whole operation."""
        if belief is None:
            return 1., None
        index = hmm.symbols.index(action)
        mass = (belief @ hmm.emission[:, index]).item()
        if not mass:
            return 0., None
        return mass, hmm_forward_update(belief, hmm.emission, hmm.transition, index)

    @classmethod
    def decode_actions(cls, *, start, labels, hmm, transition, memberships, authorize,
                       stop, score, eos, debt, failures, horizon, recovery_budget=12,
                       beam_size=3):
        """Lazy product search for context-dependent, multi-label actions.

        transition advances the domain DFA and deterministic temporal monitor.
        authorize returns projected duties or None. stop tests finite coverage,
        including any sensor forecasts. No proposal commits environment state.
        Scores use the whole action's checkpoint likelihood and one HMM emission.
        """
        def rank(path):
            return failures.get(path.actions[0], 0), debt(path), -path.score

        def bound(path):
            return -failures.get(path.actions[0], 0), path.score

        if horizon < 1 or beam_size < 1 or recovery_budget < 0:
            raise ValueError("Invalid action search bounds")
        beam, deferred = [start], []
        best = None
        stats = dict(decoder=cls.__name__, expanded=0, recovered=False, limited=False,
                     reopened=0, score=None)
        while beam:
            following = []
            for path in beam:
                stats["expanded"] += 1
                for name, ids in labels.items():
                    duties = authorize(path, name)
                    if duties is None:
                        continue
                    target = transition(path.dfa, path.monitor, name)
                    if target is None:
                        continue
                    dfa, monitor = target
                    mass, belief = cls.predict_action(hmm, path.belief, name)
                    if not mass:
                        continue
                    cost = path.score + score(path.prefix, ids) + math.log(mass)
                    if not math.isfinite(cost):
                        continue
                    child = ActionPath(cost, path.actions + (name,), path.prefix + ids,
                                       dfa, monitor, path.visited | memberships(monitor), belief, duties)
                    if stop(child):
                        final = cost + score(child.prefix, (eos,))
                        candidate = (bound(child)[0], final, child.actions)
                        if math.isfinite(final) and (best is None or candidate > best):
                            best = candidate
                    if len(child.actions) < horizon:
                        following.append(child)
            following.sort(key=rank)
            beam = following[:beam_size]
            deferred.extend(following[beam_size:])
            if best is not None:
                # Future log probabilities cannot increase a prefix score.
                if all(bound(path) <= best[:2] for path in beam):
                    beam = []
                if not beam and best[0] == 0:
                    break
            if beam or not deferred:
                continue
            if not recovery_budget:
                stats["limited"] = True
                break
            deferred.sort(key=rank)
            size = min(beam_size, recovery_budget, len(deferred))
            beam, deferred = deferred[:size], deferred[size:]
            recovery_budget -= size
            stats["recovered"] = True
            stats["reopened"] += size
        if best is None:
            return [], stats
        stats["score"] = best[1]
        return list(best[2]), stats

    def __init__(self, *, dfa, buchi: BuchiAutomaton, vocabulary, scorer_head,
                 generator=None, tokenizer=None, loop=None, max_product_states=100000):
        from .hybrid import (_backend_label_logits, _emittable_labels, _flat_ids,
                             _mask_label_logits, _select_label, _token_id_for_generated_label)

        if not isinstance(buchi, BuchiAutomaton):
            raise TypeError("buchi must be a BuchiAutomaton")
        from ..learners.hmm.discrete.discreteHMM import DiscreteHMM

        if isinstance(scorer_head, DiscreteHMM):
            symbols = scorer_head.symbols
            if (any(type(s) is not int or s not in vocabulary.alphabet for s in symbols)
                    or set(symbols) != set(range(len(symbols)))):
                raise ValueError("DiscreteHMM symbols must be a permutation of compact vocabulary labels starting at zero")
        if not buchi.alphabet <= vocabulary.alphabet or not set(dfa.alphabet) <= vocabulary.alphabet:
            raise ValueError("DFA and Büchi symbols must be compact vocabulary labels")
        self.buchi = buchi
        self.loop = None if loop is None else tuple(loop)
        product = _joint_dfa(dfa, buchi, vocabulary.eos_label, self.loop, max_product_states)
        # A standalone discrete HMM can operate entirely in compact label
        # space. Never substitute label IDs for a backend's raw token IDs.
        compact = (generator is None and tokenizer is None and vocabulary.tokenizer is None
                   and not hasattr(scorer_head, "token_id_for_label"))
        emittable = _emittable_labels
        token_id = _token_id_for_generated_label
        if compact:
            def emittable(model, vocab):
                return vocab.alphabet - {vocab.other_label}

            def token_id(model, vocab, label):
                return int(label)

        super().__init__(dfa=product, vocabulary=vocabulary, generator=generator,
                         scorer_head=scorer_head, tokenizer=tokenizer,
                         backend_label_logits=_backend_label_logits, emittable_labels=emittable,
                         flat_ids=_flat_ids, mask_label_logits=_mask_label_logits,
                         select_label=_select_label, token_id_for_generated_label=token_id)

    def decode(self, prompt_ids=(), **kwargs):
        """Use the strict decoder's greedy, sample or beam search and lookahead."""
        return self.decode_hmm_dfa(prompt_ids, **kwargs)

    def _decode_result_from_state(self, product_state, prompt_ids, *, search, metadata):
        node = self.dfa.start_state
        trace = [node]
        for label in product_state.labels:
            node = self.dfa.step(node, label)
            trace.append(node)
        return super()._decode_result_from_state(
            product_state, prompt_ids, search=search,
            metadata=dict(metadata, decode_strategy="product_hmm_dfa_buchi",
                          tracks_buchi=True, buchi_loop=self.loop,
                          acceptance_set_count=len(self.buchi.accepting_sets),
                          automaton_trace=tuple(trace)))
