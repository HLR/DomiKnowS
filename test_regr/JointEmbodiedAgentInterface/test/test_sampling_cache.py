"""Cached collection must preserve causal probabilities and differentiable replay."""

from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from ..models import JointQwenVLPlanner
from .test_stage1_dfa_loss import joint_fixture
from .test_causal_alignment import ExpandingImageProcessor


class Processor(ExpandingImageProcessor):
    def apply_chat_template(self, messages, **kwargs):
        content = messages[0]["content"]
        return "@" * sum(item["type"] == "image" for item in content) + content[-1]["text"]

    def __call__(self, **kwargs):
        batch = super().__call__(**kwargs)
        if kwargs.get("images"):
            batch["pixel_values"] = torch.zeros(1, 3)
            batch["image_grid_thw"] = torch.ones(1, 3, dtype=torch.long)
        return batch


class CachedBackbone(torch.nn.Module):
    def __init__(self, returns_cache=True):
        super().__init__()
        self.embedding = torch.nn.Embedding(1024, 8)
        self.embedding.weight.data.copy_(torch.arange(8).expand(1024, 8) / 1024)
        self.config = SimpleNamespace(hidden_size=8)
        self.gradient_checkpointing = True
        self.returns_cache = returns_cache
        self.calls = []
        self.rope_deltas = None
        self.cached_length = 0
        self.visual_prefill = False

    def forward(self, input_ids, past_key_values=None, use_cache=False, **kwargs):
        self.calls.append((input_ids.shape[1], use_cache, self.gradient_checkpointing))
        if use_cache:
            assert not torch.is_grad_enabled()
            assert not self.gradient_checkpointing
        if past_key_values is not None:
            assert "pixel_values" not in kwargs
            positions = kwargs["position_ids"]
            delta = -15 if self.visual_prefill else 0
            expected = torch.arange(self.cached_length, self.cached_length + input_ids.shape[1]) + delta
            assert torch.equal(positions.reshape(-1, input_ids.shape[1])[0], expected)
            self.cached_length += input_ids.shape[1]
        elif use_cache:
            self.cached_length = input_ids.shape[1]
            self.visual_prefill = "pixel_values" in kwargs
            if self.visual_prefill:
                self.rope_deltas = torch.tensor([[-15]])
        hidden = self.embedding(input_ids).cumsum(1)
        if past_key_values is not None:
            hidden = hidden + past_key_values
        cache = hidden[:, -1:].detach() if use_cache and self.returns_cache else None
        return SimpleNamespace(hidden_states=(hidden,), past_key_values=cache)


def planner_for(runtime, returns_cache=True):
    planner = JointQwenVLPlanner(CachedBackbone(returns_cache), Processor(),
        eai_vocabulary=runtime.eai_vocabulary, vlabench_vocabulary=runtime.vlabench_vocabulary)
    generator = torch.Generator().manual_seed(31)
    with torch.no_grad():
        for domain in ("eai", "vlabench"):
            head = planner.label_heads[domain]
            head.weight.copy_(torch.randn(head.weight.shape, generator=generator) / 10)
            head.bias.zero_()
            head.bias[planner.vocabulary(domain).eos_label] = -10000
    planner.free_decoding = True
    return planner


@pytest.mark.parametrize("domain", ["eai", "vlabench"])
def test_cached_sampling_matches_dense_and_replay_with_less_prefill_work(joint_fixture, domain):
    _, runtime = joint_fixture
    planner = planner_for(runtime)
    context = {"instruction": "test", "images": (object(),), "entity_table": ("button0", "bowl")}
    collection = []
    with torch.no_grad():
        planner.sampling_use_cache = False
        dense_labels, dense_logprob = planner.sample_labels(domain, context, None, max_steps=4, deterministic=True)
        dense_work = sum(call[0] for call in planner.model.calls)
        planner.model.calls.clear()
        planner.sampling_use_cache = True
        cached_labels, cached_logprob = planner.sample_labels(domain, context, None, max_steps=4, deterministic=True,
                                                             policy_trace=collection)
    assert cached_labels == dense_labels
    torch.testing.assert_close(cached_logprob, dense_logprob)
    assert sum(call[0] for call in planner.model.calls) < dense_work
    assert planner.model.gradient_checkpointing and planner.model.training
    # Replay still builds a full differentiable trajectory, with checkpointing restored.
    prepared = planner.prepare_replay_context(domain, context)
    policy_replay = planner.replay_labels_policy(domain, prepared, cached_labels, None, max_steps=4)
    replayed = policy_replay.logprob
    assert [row["label"] for row in collection] == cached_labels
    assert [tuple(row["allowed"]) for row in collection] == list(policy_replay.allowed_ids)
    torch.testing.assert_close(torch.tensor([row["logprob"] for row in collection]),
                               torch.stack(policy_replay.chosen_log_probs))
    step_replay = list(planner.replay_policy_steps(domain, context, cached_labels, None,
                                                   max_steps=4, prefixwise=True))
    assert [tuple(allowed.tolist()) for _, _, allowed in step_replay] == list(policy_replay.allowed_ids)
    torch.testing.assert_close(torch.stack([chosen for chosen, _, _ in step_replay]),
                               torch.stack(policy_replay.chosen_log_probs))
    torch.testing.assert_close(replayed, cached_logprob)
    (-replayed).backward()
    assert planner.label_heads[domain].weight.grad is not None
    assert planner.model.calls[-1][1:] == (False, True)


def test_cacheless_backbones_keep_working(joint_fixture):
    _, runtime = joint_fixture
    planner = planner_for(runtime, returns_cache=False)
    with torch.no_grad():
        labels, _ = planner.sample_labels("eai", {"instruction": "test"}, None, max_steps=3, deterministic=True)
    assert len(labels) == 3
    assert all(call[0] > 3 for call in planner.model.calls)
    assert planner.model.gradient_checkpointing


def test_vlabench_replay_owns_the_camera_pixels_after_rollout_cleanup(joint_fixture):
    class PixelReadingProcessor(Processor):
        def __init__(self):
            self.frames = []

        def __call__(self, **kwargs):
            self.frames.append(tuple(image.tobytes() for image in kwargs.get("images") or ()))
            return super().__call__(**kwargs)

    _, runtime = joint_fixture
    planner = planner_for(runtime)
    planner.processor = PixelReadingProcessor()
    view = planner.for_domain("vlabench")
    with Image.new("RGB", (8, 6), (31, 72, 109)) as camera:
        expected = camera.tobytes()
        prepared = view.prepare_replay_context({"instruction": "Press", "images": [camera], "entity_table": ("button0",)})
        with torch.no_grad():
            encoded = view.encode_replay_context(prepared)
            labels, collected = view.sample_labels_from_context(encoded, None, max_steps=3, deterministic=True)

    # The rollout owns and closes its views before a policy update runs.
    camera.close()
    replayed = view.replay_labels_logprob(prepared, labels, None, max_steps=3)
    torch.testing.assert_close(replayed, collected)
    assert all(frames == (expected,) for frames in planner.processor.frames)
    (-replayed).backward()
    assert planner.label_heads["vlabench"].weight.grad is not None


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_text_prefix_batch_matches_individual_forwards_and_gradients(joint_fixture, device):
    _, runtime = joint_fixture
    planner = planner_for(runtime).to(device)
    eos = planner.vocabulary("eai").eos_label
    first, second = [i for i in range(3) if i != eos][:2]
    prefixes = torch.tensor([[eos, first, eos, eos], [eos, first, second, first]], device=device)
    context = {"instruction": "test"}
    batch = planner.sequence_logits("eai", context, prefixes)
    assert len(planner.model.calls) == 1
    individual = torch.cat([planner.sequence_logits("eai", context, row) for row in prefixes])
    torch.testing.assert_close(batch, individual)
    weight = planner.label_heads["eai"].weight
    batch_gradient, = torch.autograd.grad(batch.sum(), weight)
    individual_gradient, = torch.autograd.grad(individual.sum(), weight)
    torch.testing.assert_close(batch_gradient, individual_gradient)


def test_joint_image_batches_restore_observation_order_and_keep_adapter_fallback(joint_fixture, monkeypatch):
    _, runtime = joint_fixture

    class ImageBackbone(CachedBackbone):
        def forward(self, input_ids, pixel_values, **kwargs):
            output = super().forward(input_ids, **kwargs)
            output.hidden_states = (output.hidden_states[-1] + pixel_values[:, None, :1],)
            return output

    model = ImageBackbone()
    model.config.model_type = "qwen3_vl"
    planner = JointQwenVLPlanner(model, Processor(), eai_vocabulary=runtime.eai_vocabulary,
                                vlabench_vocabulary=runtime.vlabench_vocabulary)

    def prepare(_domain, context, tokens):
        length = context["length"]
        return {"input_ids": torch.arange(length)[None, :], "pixel_values": torch.tensor([[context["image"]]]),
                "image_grid_thw": torch.tensor([[1, 1, 1]])}, [length - 2, length - 1]

    monkeypatch.setattr(planner, "_prepare_inputs_and_boundaries", prepare)
    rows = [({"length": 7, "image": 3.0}, ("x",)), ({"length": 3, "image": 5.0}, ("y",))]
    expected = tuple(planner.causal_label_features("vlabench", context, tokens) for context, tokens in rows)
    model.calls.clear()
    actual = planner.batched_causal_label_features("vlabench", rows)
    assert len(model.calls) == 1
    for output, single in zip(actual, expected):
        torch.testing.assert_close(output, single)

    model.calls.clear()
    model.config.model_type = "custom-vision-model"
    fallback = planner.batched_causal_label_features("vlabench", rows)
    assert len(model.calls) == 2
    for output, single in zip(fallback, expected):
        torch.testing.assert_close(output, single)


def test_graph_policy_replay_keeps_one_native_logit_position(joint_fixture):
    _, runtime = joint_fixture

    class Backbone(CachedBackbone):
        def forward(self, input_ids, *, logits_to_keep=0, **kwargs):
            result = super().forward(input_ids, **kwargs)
            result.logits = result.hidden_states[-1][:, -logits_to_keep:, :]
            self.native_positions = result.logits.shape[1]
            return result

    class Wrapper(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = Backbone()

        def get_base_model(self):
            return self.inner

        def forward(self, **kwargs):
            return self.inner(**kwargs)

    model = Wrapper()
    planner = JointQwenVLPlanner(model, Processor(), hidden_size=8,
        eai_vocabulary=runtime.eai_vocabulary, vlabench_vocabulary=runtime.vlabench_vocabulary)
    planner.free_decoding = True
    vocab = runtime.eai_vocabulary
    label = next(i for i in range(vocab.label_count) if i != vocab.eos_label)
    labels = (label, vocab.eos_label)
    context = {"instruction": "Pick the apple"}

    def replay():
        policy = planner.replay_labels_policy("eai", context, labels, None, max_steps=2)
        gradients = torch.autograd.grad(policy.logprob, (model.inner.embedding.weight, planner.label_heads["eai"].weight))
        return policy, gradients

    actual, gradients = replay()
    assert model.inner.native_positions == 1
    planner._supports_logits_to_keep = False  # exercise the full native projection as the reference
    expected, expected_gradients = replay()
    assert model.inner.native_positions > 1
    torch.testing.assert_close(actual.logprob, expected.logprob)
    torch.testing.assert_close(actual.log_probs, expected.log_probs)
    torch.testing.assert_close(gradients, expected_gradients)


def test_text_sampling_after_images_does_not_reuse_stale_visual_rope_offsets(joint_fixture):
    _, runtime = joint_fixture
    planner = planner_for(runtime)
    with torch.no_grad():
        planner.sample_labels("vlabench", {"instruction": "test", "images": (object(),)}, None, max_steps=3)
        assert planner.model.rope_deltas is not None
        planner.sample_labels("eai", {"instruction": "test"}, None, max_steps=3)


def test_checkpoint_flags_are_restored_if_sampling_forward_raises(joint_fixture, monkeypatch):
    _, runtime = joint_fixture
    planner = planner_for(runtime)

    def fail(**kwargs):
        assert not planner.model.gradient_checkpointing
        raise RuntimeError("forward failed")

    monkeypatch.setattr(planner.model, "forward", fail)
    with pytest.raises(RuntimeError, match="forward failed"), torch.no_grad():
        planner.sample_labels("eai", {"instruction": "test"}, None, max_steps=3)
    assert planner.model.gradient_checkpointing and planner.model.training


@pytest.mark.parametrize("replay_available", [False, True])
def test_simulator_collection_disables_gradients_only_when_replay_is_available(replay_available):
    from test_regr.VLABenchAgentInterface.simulation.program import VLABenchHierarchicalReinforcementProgram

    parameter = torch.nn.Parameter(torch.tensor(2.0))
    seen = []

    def sample(**kwargs):
        seen.append(torch.is_grad_enabled())
        return parameter.square()

    program = SimpleNamespace(planner_head=SimpleNamespace(sample_with_logprob=sample))
    result = VLABenchHierarchicalReinforcementProgram._sample_planner_candidate(
        program, replay_available=replay_available)
    assert seen == [not replay_available]
    assert result.requires_grad == (not replay_available)
    assert torch.is_grad_enabled()
