"""Use the actual joint runtime with a tiny HMM over domain labels."""
import torch

from domiknows.generation import DiscreteHMM
from ..embodied import create_agent
from .test_joint_pipeline import joint_fixture


def test_joint_temporal_label_search(joint_fixture):
    examples, runtime = joint_fixture
    vocab = runtime.vlabench_vocabulary
    visual = [vocab.label_for_token(t) for t in
              ("skill:press", "arg:target_entity_name", "obj:1", vocab.eos_token)]
    scene = dict(entities=("table", "button1"), task="select_painting")
    eai = examples[0]["target_action_labels"].tolist()[:2] + [runtime.eai_vocabulary.eos_label]
    for domain, labels, observation in [("vlabench", visual, scene), ("eai", eai, {})]:
        # A finite chain with exactly one supported sequence at this horizon.
        n = len(labels)
        symbols = sorted(set(labels))
        emission = torch.zeros(n, len(symbols))
        for i, label in enumerate(labels):
            emission[i, symbols.index(label)] = 1
        hmm = DiscreteHMM(torch.eye(n).roll(1, dims=1), emission, torch.eye(n)[0], symbols=symbols)
        agent = create_agent(runtime, domain, temporal_labels={"start": labels[0], "end": labels[-1]},
                             temporal={"finish": "responseL(did_start('op'), did_end('op'))",
                                       "visit": "recursL(did_start('op'))"}, max_tokens=n)
        with agent.episode(observation, hmm=hmm) as ep:
            assert ep.plan() == tuple(labels)
            assert ep.validate(labels).accepted
            assert not ep.product.last_plan[-1].temporal.pending
            assert ep.product.last_plan[-1].round_complete
