"""Model configuration for data-identity inference."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


RANKS = ("domain", "phylum", "class", "order", "family", "genus")


@dataclass
class GutMIMConfig:
    data_task_class_counts: tuple[int, ...]
    d_model: int = 512
    num_layers: int = 6
    num_heads: int = 8
    intermediate_size: int = 2048
    dropout: float = 0.1
    backbone: str = "performer"
    taxonomy_dim: int = 128
    cooccurrence_dim: int = 128
    gate_hidden_dim: int = 256
    gate_dropout: float = 0.1
    gate_temperature: float = 1.0
    gate_min_weight: float = 0.05
    max_len: int = 512

    def __post_init__(self) -> None:
        self.data_task_class_counts = tuple(int(value) for value in self.data_task_class_counts)
        if len(self.data_task_class_counts) != 6 or any(value <= 0 for value in self.data_task_class_counts):
            raise ValueError("data_task_class_counts must contain six positive values")
        if self.d_model <= 0 or self.d_model % self.num_heads != 0:
            raise ValueError("d_model must be positive and divisible by num_heads")
        if self.num_layers < 1 or self.num_heads < 1 or self.intermediate_size < 1:
            raise ValueError("model depth, heads, and intermediate size must be positive")
        if self.taxonomy_dim != 128 or self.cooccurrence_dim != 128:
            raise ValueError("offline prior dimensions are fixed at 128")
        if self.backbone != "performer":
            raise ValueError("the canonical pretraining backbone must be Performer")
        if not 0.0 <= self.dropout < 1.0 or not 0.0 <= self.gate_dropout < 1.0:
            raise ValueError("dropout values must be in [0, 1)")
        if self.gate_temperature <= 0 or self.max_len < 1:
            raise ValueError("gate_temperature and max_len must be positive")
        if self.gate_min_weight < 0 or self.gate_min_weight * 3 >= 1:
            raise ValueError("gate_min_weight must satisfy 0 <= epsilon < 1/3")
