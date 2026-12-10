"""Typed boundary checks for the current data-identity model contract."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch


TAXONOMY_LEVELS = 6
PAD_ID = 0
NORMAL_ID = 1
MODEL_INPUT_FIELDS = (
    "token_ids",
    "data_taxon_ids",
    "data_residual_ids",
    "reference_anchor_id",
    "reference_match_depth",
    "cooccurrence_id",
    "co_available",
    "abund_vals",
    "input_mask",
)


@dataclass(frozen=True)
class ModelInputs:
    values: Mapping[str, Any]


@dataclass(frozen=True)
class Targets:
    values: Mapping[str, Any]


def validate_model_inputs(batch: Mapping[str, Any]) -> None:
    missing = [name for name in MODEL_INPUT_FIELDS if name not in batch]
    if missing:
        raise ValueError(f"model inputs are missing fields: {missing}")
    token_ids = batch["token_ids"]
    input_mask = batch["input_mask"].bool()
    if token_ids.ndim != 2 or tuple(input_mask.shape) != tuple(token_ids.shape):
        raise ValueError("token_ids and input_mask must have shape [B, L]")
    if torch.any(batch["input_mask"] & token_ids.eq(PAD_ID)) or torch.any(~input_mask & token_ids.ne(PAD_ID)):
        raise ValueError("PAD=0 and input_mask must describe the same positions")
    for name in MODEL_INPUT_FIELDS:
        if name != "token_ids" and tuple(batch[name].shape) != tuple(token_ids.shape):
            raise ValueError(f"{name} must have shape [B, L]")
    for name in ("data_taxon_ids", "data_residual_ids", "reference_anchor_id", "reference_match_depth", "cooccurrence_id"):
        if torch.any(batch[name].long().lt(0)):
            raise ValueError(f"{name} must be non-negative")
    if torch.any(batch["reference_match_depth"].long().gt(TAXONOMY_LEVELS)):
        raise ValueError("reference_match_depth cannot exceed six")
    if torch.any(batch["reference_anchor_id"].eq(0) & batch["reference_match_depth"].ne(0)):
        raise ValueError("reference anchor zero requires reference_match_depth zero")
    if torch.any(batch["co_available"].bool() & batch["cooccurrence_id"].eq(0)):
        raise ValueError("co_available cannot be true for cooccurrence row zero")
    pad = ~input_mask
    for name in ("data_taxon_ids", "data_residual_ids", "reference_anchor_id", "reference_match_depth", "cooccurrence_id"):
        if torch.any(batch[name][pad] != 0):
            raise ValueError(f"PAD positions must have zero {name}")


def validate_data_targets(batch: Mapping[str, Any]) -> None:
    required = ("taxonomy_ids", "taxonomy_level_mask", "data_trusted_depth", "task_node_id")
    missing = [name for name in required if name not in batch]
    if missing:
        raise ValueError(f"data targets are missing fields: {missing}")
    mask = batch["taxonomy_level_mask"].bool()
    if mask.ndim != 3 or mask.shape[-1] != TAXONOMY_LEVELS:
        raise ValueError("taxonomy_level_mask must have shape [B, L, 6]")
    if torch.any(mask[..., 1:] & ~mask[..., :-1]):
        raise ValueError("taxonomy_level_mask must be a contiguous trusted prefix")
    depth = batch["data_trusted_depth"].long()
    if torch.any(depth.lt(0)) or torch.any(depth.gt(TAXONOMY_LEVELS)):
        raise ValueError("data_trusted_depth must be between zero and six")
    if torch.any(mask.long().sum(dim=-1).gt(depth)):
        raise ValueError("taxonomy target mask cannot extend beyond data_trusted_depth")
    if torch.any(batch["taxonomy_ids"].long().lt(-1)):
        raise ValueError("taxonomy target IDs must be -1 or non-negative")


def model_input_dict(batch: Mapping[str, Any]) -> dict[str, Any]:
    result = {name: batch[name] for name in MODEL_INPUT_FIELDS}
    for name in ("taxonomy_task_mask", "cooccurrence_task_mask", "abundance_task_mask"):
        if name in batch:
            result[name] = batch[name]
    validate_model_inputs(result)
    return result
