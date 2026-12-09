"""Batch aligned sequence inputs while keeping model-specific inputs with the adapter."""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from operator import index
from typing import Any

import torch
from torch.nn.utils.rnn import pad_sequence


@dataclass(frozen=True)
class BatchTransfer:
    """Use the same device policy for DataLoader pinning and tensor transfer."""

    device: str | torch.device

    def __post_init__(self):
        object.__setattr__(self, "device", torch.device(self.device))

    @property
    def pin_memory(self) -> bool:
        return self.device.type == "cuda"

    def move(self, *tensors: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(value.to(self.device, non_blocking=self.pin_memory) for value in tensors)

    def move_inputs(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Move tensors in a model input tree and retain non-tensor metadata."""
        def move(value):
            if torch.is_tensor(value):
                return value.to(self.device, non_blocking=self.pin_memory)
            if isinstance(value, Mapping):
                return {key: move(item) for key, item in value.items()}
            if isinstance(value, tuple) and hasattr(value, "_fields"):
                return type(value)(*(move(item) for item in value))
            if isinstance(value, (list, tuple)):
                return type(value)(move(item) for item in value)
            # Some processors provide tensor containers with their own device API.
            return value.to(self.device) if callable(getattr(value, "to", None)) else value

        return {key: move(value) for key, value in inputs.items()}


def bucket_sequence_batches(lengths: Sequence[int], *, max_batch_size: int,
                            max_padded_tokens: int | None = None) -> tuple[tuple[int, ...], ...]:
    """Group original row indices by length under batch and padded-token limits.

    Sequences larger than the token budget run individually. Equal-length rows
    retain their relative order. Use the returned indices to restore input order.
    """
    max_batch_size = index(max_batch_size)
    limit = None if max_padded_tokens is None else index(max_padded_tokens)
    lengths = tuple(map(index, lengths))
    if max_batch_size < 1 or (limit is not None and limit < 1) or any(length < 1 for length in lengths):
        raise ValueError("sequence lengths and batching limits must be positive")
    batches, pending = [], []
    for row in sorted(range(len(lengths)), key=lengths.__getitem__):
        if pending and (len(pending) == max_batch_size or (limit is not None and
                                                         (len(pending) + 1) * lengths[row] > limit)):
            batches.append(tuple(pending))
            pending = []
        pending.append(row)
    if pending:
        batches.append(tuple(pending))
    return tuple(batches)


def collate_sequence_inputs(
    rows: Sequence[Mapping[str, torch.Tensor]],
    padding: Mapping[str, int],
    *,
    sequence_key: str = "input_ids",
    mask_key: str = "attention_mask",
    concatenate: Collection[str] = (),
) -> dict[str, torch.Tensor] | None:
    """Right-pad compatible single-example ``[1, length]`` model inputs.

    The caller declares which keys can be padded and their pad values. Use
    ``concatenate`` for model inputs already flattened along their leading
    axis, such as image patches and image grids. These are concatenated in
    row order with matching trailing shapes. Return
    None for incompatible rows so the caller can use model-specific collation
    or forward the examples individually. Input row order is preserved.
    """
    if not rows:
        raise ValueError("sequence collation requires at least one row")
    keys = rows[0].keys()
    concatenate = frozenset(concatenate)
    if concatenate & padding.keys() or sequence_key in concatenate or mask_key in concatenate:
        raise ValueError("each model input needs a single collation rule")
    if sequence_key not in keys or not keys <= padding.keys() | concatenate:
        return None
    reference = rows[0][sequence_key]
    if not torch.is_tensor(reference):
        return None
    for row in rows:
        if row.keys() != keys or not torch.is_tensor(row[sequence_key]):
            return None
        sequence = row[sequence_key]
        if sequence.ndim != 2 or sequence.shape[0] != 1:
            return None
        for key, value in row.items():
            if (not torch.is_tensor(value) or value.device != reference.device or value.dtype != rows[0][key].dtype):
                return None
            if key in concatenate:
                if value.ndim < 1 or value.shape[1:] != rows[0][key].shape[1:]:
                    return None
            elif value.shape != sequence.shape:
                return None
    batch = {}
    for key in keys:
        values = [row[key] for row in rows]
        if key in concatenate:
            batch[key] = torch.cat(values, dim=0)
        else:
            batch[key] = pad_sequence([value[0] for value in values], batch_first=True, padding_value=padding[key])
    if mask_key not in batch:
        length = torch.tensor([row[sequence_key].shape[1] for row in rows], device=reference.device)
        positions = torch.arange(batch[sequence_key].shape[1], device=reference.device)
        batch[mask_key] = (positions < length[:, None]).long()
    return batch


def gather_sequence_positions(hidden: torch.Tensor, positions: Sequence[Sequence[int]]) -> tuple[torch.Tensor, ...]:
    """Gather ragged per-row token positions from a batched hidden-state tensor."""
    if hidden.ndim < 2 or len(positions) != hidden.shape[0]:
        raise ValueError("supply positions for every hidden-state row")
    lengths = [len(row) for row in positions]
    columns = [index(column) for row in positions for column in row]
    if any(column < 0 or column >= hidden.shape[1] for column in columns):
        raise ValueError("causal position is outside the sequence")
    indices = torch.tensor([
        [row for row, length in enumerate(lengths) for _ in range(length)], columns,
    ], device=hidden.device, dtype=torch.long)
    return hidden[indices[0], indices[1]].split(lengths)
