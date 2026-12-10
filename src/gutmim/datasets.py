"""Explicit sample-aligned data for generic training tasks."""
from collections.abc import Mapping
from dataclasses import dataclass
import torch
from torch.utils.data import Dataset

@dataclass
class TrainingBatch:
    features: object
    taxonomy_nodes: torch.Tensor
    labels: tuple | None

    def to(self, device):
        return TrainingBatch(self.features.to(device), self.taxonomy_nodes.to(device), self.labels)

class GutMIMDataset(Dataset):
    def __init__(self, processor, *, abundance, taxonomy, labels=None):
        if not isinstance(abundance, Mapping) or not abundance or not isinstance(taxonomy, Mapping):
            raise ValueError("provide nonempty sample-abundance mappings and a taxonomy mapping")
        if any(not isinstance(key, str) or not key for key in abundance):
            raise ValueError("sample IDs must be nonempty strings")
        if labels is not None and (not isinstance(labels, Mapping) or set(labels) != set(abundance)):
            raise ValueError("labels must map exactly the provided sample IDs")
        self.processor, self.abundance, self.taxonomy = processor, abundance, taxonomy
        self.labels = labels
        self.sample_ids = tuple(abundance)

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        return self.sample_ids[index]

    def collate(self, sample_ids):
        features = self.processor(abundance={key: self.abundance[key] for key in sample_ids}, taxonomy=self.taxonomy)
        nodes = torch.zeros_like(features.model_inputs["token_ids"])
        for row, keys in enumerate(features.token_keys):
            nodes[row, :len(keys)] = torch.tensor([self.processor.vocabulary.task_node_id(key) for key in keys])
        labels = None if self.labels is None else tuple(self.labels[key] for key in sample_ids)
        return TrainingBatch(features, nodes, labels)
