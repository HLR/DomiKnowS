from collections import namedtuple

import pytest
import torch

from domiknows.generation import BatchTransfer, bucket_sequence_batches, collate_sequence_inputs, gather_sequence_positions


def test_batches_respect_padding_budget_and_can_restore_original_order():
    assert bucket_sequence_batches([9, 3, 5, 3, 15, 6], max_batch_size=3, max_padded_tokens=12) == (
        (1, 3), (2, 5), (0,), (4,),
    )
    assert bucket_sequence_batches([], max_batch_size=4) == ()
    with pytest.raises(ValueError, match="positive"):
        bucket_sequence_batches([0], max_batch_size=4)


def test_multimodal_collation_preserves_patch_grid_and_position_order():
    rows = [
        {"input_ids": torch.tensor([[5, 8, 9]]), "pixel_values": torch.full((2, 3), 1.0),
         "image_grid_thw": torch.tensor([[1, 1, 2]])},
        {"input_ids": torch.tensor([[6, 7]]), "pixel_values": torch.full((3, 3), 2.0),
         "image_grid_thw": torch.tensor([[1, 1, 1], [1, 1, 2]])},
    ]
    padding = {"input_ids": 99}
    image_fields = {"pixel_values", "image_grid_thw"}
    assert collate_sequence_inputs(rows, padding) is None
    batched = collate_sequence_inputs(rows, padding, concatenate=image_fields)
    assert batched["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batched["input_ids"].tolist() == [[5, 8, 9], [6, 7, 99]]
    assert batched["pixel_values"][:, 0].tolist() == [1, 1, 2, 2, 2]
    assert batched["image_grid_thw"].tolist() == [[1, 1, 2], [1, 1, 1], [1, 1, 2]]
    incompatible = {**rows[1], "pixel_values": torch.zeros(3, 4)}
    assert collate_sequence_inputs([rows[0], incompatible], padding, concatenate=image_fields) is None

    hidden = torch.arange(12.0).reshape(2, 3, 2).requires_grad_()
    first, second = gather_sequence_positions(hidden, [[0, 2], [1]])
    torch.testing.assert_close(first, hidden[0, [0, 2]])
    torch.testing.assert_close(second, hidden[1, [1]])
    (first.sum() + second.sum()).backward()
    assert hidden.grad[:, :, 0].tolist() == [[1, 0, 1], [0, 1, 0]]
    with pytest.raises(ValueError, match="outside the sequence"):
        gather_sequence_positions(hidden, [[0, 3], [1]])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_batch_transfer_handles_nested_tensor_inputs_without_touching_metadata(device):
    pair = namedtuple("Pair", "values name")
    transfer = BatchTransfer(device)
    source = torch.tensor([4, 5])
    if transfer.pin_memory:
        source = source.pin_memory()
    inputs = {"observations": [pair(source, "camera")], "frame_ids": (2, 3), "enabled": True}
    moved = transfer.move_inputs(inputs)
    assert isinstance(moved["observations"][0], pair)
    assert moved["observations"][0].values.device.type == device
    assert moved["observations"][0].values.tolist() == [4, 5]
    assert moved["observations"][0].name == "camera"
    assert moved["frame_ids"] == (2, 3) and moved["enabled"] is True
    assert inputs["observations"][0].values.device.type == "cpu"


def _tiny_qwen3():
    transformers = pytest.importorskip("transformers")
    model_type = getattr(transformers, "Qwen3VLForConditionalGeneration", None)
    if model_type is None:
        pytest.skip("installed Transformers does not provide Qwen3-VL")
    config = transformers.Qwen3VLConfig(
        text_config={"vocab_size": 64, "hidden_size": 32, "intermediate_size": 48, "num_hidden_layers": 2,
                     "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
                     "max_position_embeddings": 128, "pad_token_id": 0,
                     "rope_parameters": {"rope_type": "default", "mrope_section": [2, 1, 1], "rope_theta": 10000.0}},
        vision_config={"depth": 2, "hidden_size": 32, "intermediate_size": 48, "num_heads": 4,
                       "patch_size": 2, "temporal_patch_size": 1, "spatial_merge_size": 2,
                       "out_hidden_size": 32, "num_position_embeddings": 16, "deepstack_visual_indexes": [0]},
        image_token_id=61, video_token_id=63, vision_start_token_id=60, vision_end_token_id=62,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        return model_type(config).eval()


def _qwen3_inputs():
    rng = torch.Generator().manual_seed(52)
    rows = []
    for text, grids in (([6, 60, 61, 62, 7, 8, 9], [[1, 2, 2]]),
                        ([10, 60, 61, 62, 9, 60, 61, 61, 62, 15], [[1, 2, 2], [1, 2, 4]])):
        ids = torch.tensor([text])
        grid = torch.tensor(grids)
        rows.append({"input_ids": ids, "mm_token_type_ids": (ids == 61).int(),
                     "pixel_values": torch.randn(int(grid.prod(dim=1).sum()), 12, generator=rng),
                     "image_grid_thw": grid})
    return rows


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_native_qwen3_batch_matches_individual_image_forwards(device):
    model = _tiny_qwen3().to(device)
    rows = _qwen3_inputs()
    transfer = BatchTransfer(device)
    batch = collate_sequence_inputs(rows, {"input_ids": 0, "mm_token_type_ids": 0},
                                     concatenate={"image_grid_thw", "pixel_values"})
    assert batch is not None
    with torch.no_grad():
        batched = model(**transfer.move_inputs(batch), output_hidden_states=True, use_cache=False).hidden_states[-1]
        for index, row in enumerate(rows):
            single = model(**transfer.move_inputs(row), output_hidden_states=True, use_cache=False).hidden_states[-1]
            torch.testing.assert_close(batched[index, :single.shape[1]], single[0], atol=1e-5, rtol=1e-4)
