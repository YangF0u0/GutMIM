"""Conditional data-taxonomy-path MTM and abundance MVM heads."""
from __future__ import annotations

import math
from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from gutmim.taxonomy import ROOT_NODE_ID, TAXONOMY_DIMENSION, TaskVocabulary


def build_visible_identity_candidate_mask(
    data_taxon_ids: torch.Tensor,
    task_node_ids: torch.Tensor | None,
    input_mask: torch.Tensor,
    positions: torch.Tensor,
    *,
    node_count: int,
    leaf_nodes: torch.Tensor,
    depths: torch.Tensor,
    data_to_task_node: Mapping[int, int],
    task_to_data_count: Mapping[int, int],
) -> torch.Tensor:
    """Return legal terminal candidates after excluding strictly impossible visible identities.

    Only complete, uniquely mapped identities that remain visible in model_inputs are
    excluded. Hidden labels and partial paths are intentionally not consulted.
    """
    if data_taxon_ids.ndim != 2 or input_mask.shape != data_taxon_ids.shape:
        raise ValueError("identity inputs must share shape [B, L]")
    if task_node_ids is not None and task_node_ids.shape != data_taxon_ids.shape:
        raise ValueError("optional task identity inputs must share shape [B, L]")
    if positions.ndim != 2 or positions.shape[-1] != 2:
        raise ValueError("taxonomy positions must have shape [N, 2]")
    if leaf_nodes.shape != (node_count,) or depths.shape != (node_count,):
        raise ValueError("taxonomy tree metadata has an incompatible shape")
    if positions.numel() and (
        positions[:, 0].lt(0).any()
        or positions[:, 0].ge(data_taxon_ids.shape[0]).any()
        or positions[:, 1].lt(0).any()
        or positions[:, 1].ge(data_taxon_ids.shape[1]).any()
    ):
        raise ValueError("taxonomy positions are outside the model input")
    masks = leaf_nodes.to(device=data_taxon_ids.device, dtype=torch.bool).unsqueeze(0).expand(positions.shape[0], -1).clone()
    if not positions.numel():
        return masks
    for row in torch.unique(positions[:, 0]).detach().cpu().tolist():
        row_id = int(row)
        visible = input_mask[row_id].bool() & data_taxon_ids[row_id].gt(0)
        visible_ids = data_taxon_ids[row_id, visible].detach().cpu().tolist()
        if len(visible_ids) != len(set(int(value) for value in visible_ids)):
            raise ValueError(f"sample row {row_id} contains duplicate visible data identities")
        excluded: list[int] = []
        for column in torch.nonzero(visible, as_tuple=False).flatten().detach().cpu().tolist():
            data_id = int(data_taxon_ids[row_id, column].item())
            mapped_task = int(data_to_task_node.get(data_id, 0))
            if task_node_ids is not None:
                task_id = int(task_node_ids[row_id, column].item())
                if task_id != mapped_task:
                    if task_id != 0 or mapped_task != 0:
                        raise ValueError(f"visible data identity {data_id} maps to task node {mapped_task}, not {task_id}")
                    continue
            task_id = mapped_task
            if task_id <= 0 or task_id >= node_count:
                continue
            if int(depths[task_id].item()) != TAXONOMY_DIMENSION or not bool(leaf_nodes[task_id].item()):
                continue
            if int(task_to_data_count.get(task_id, 0)) == 1:
                excluded.append(task_id)
        rows = positions[:, 0].eq(row_id)
        if excluded:
            row_indices = torch.nonzero(rows, as_tuple=False).flatten()
            column_indices = torch.tensor(sorted(set(excluded)), dtype=torch.long, device=masks.device)
            masks[row_indices[:, None], column_indices[None, :]] = False
    return masks


class TaxonomyPathHead(nn.Module):
    """Conditional normalization over the frozen trusted data-identity tree."""

    def __init__(self, d_model: int, task_vocabulary_manifest: str):
        super().__init__()
        vocabulary = TaskVocabulary.load(task_vocabulary_manifest)
        self.node_count = vocabulary.node_count
        parents = tuple(int(value) for value in vocabulary.task_parent_node)
        depths = [int(value) for value in vocabulary.task_depths]
        path_nodes = torch.full((self.node_count, TAXONOMY_DIMENSION), -1, dtype=torch.long)
        children: list[list[int]] = [[] for _ in range(self.node_count)]
        for node_id in range(1, self.node_count):
            parent = parents[node_id]
            children[parent].append(node_id)
            current = node_id
            reverse_path: list[int] = []
            while current != ROOT_NODE_ID:
                reverse_path.append(current)
                current = parents[current]
            path = list(reversed(reverse_path))
            if len(path) != depths[node_id]:
                raise ValueError("data task vocabulary depth does not match its parent tree")
            path_nodes[node_id, : len(path)] = torch.tensor(path, dtype=torch.long)
        self.register_buffer("parents", torch.tensor(parents, dtype=torch.long), persistent=False)
        self.register_buffer("depths", torch.tensor(depths, dtype=torch.long), persistent=False)
        self.register_buffer("path_nodes", path_nodes, persistent=False)
        self.register_buffer("leaf_nodes", torch.tensor([not values for values in children], dtype=torch.bool), persistent=False)
        self.child_ids = tuple(tuple(values) for values in children)
        leaf_node_ids = tuple(node_id for node_id in range(1, self.node_count) if not children[node_id])
        descendant_leaf_ids: list[list[int]] = [[] for _ in range(self.node_count)]
        for leaf_id in leaf_node_ids:
            current = leaf_id
            while current != ROOT_NODE_ID:
                descendant_leaf_ids[current].append(leaf_id)
                current = parents[current]
        self.leaf_node_ids = leaf_node_ids
        self.full_depth_leaf_ids = tuple(node_id for node_id in leaf_node_ids if depths[node_id] == TAXONOMY_DIMENSION)
        self.descendant_leaf_ids = tuple(tuple(values) for values in descendant_leaf_ids)
        self.training_frequency_by_node: dict[int, int] | None = None
        self.candidate_aware_loss = False
        self.complex_family_node_ids = frozenset(
            node_id
            for node_id in range(1, self.node_count)
            if depths[node_id] == TAXONOMY_DIMENSION - 1
            and sum(depths[leaf_id] == TAXONOMY_DIMENSION for leaf_id in self.descendant_leaf_ids[node_id]) > 1
        )
        data_to_task_node: dict[int, int] = {}
        task_to_data_count: dict[int, int] = {}
        for row in vocabulary.manifest.get("data_identity_registry", []):
            data_id = int(row["data_taxon_id"])
            task_id = vocabulary.task_node_id(str(row["data_taxon_key"]))
            if task_id > 0:
                data_to_task_node[data_id] = task_id
                task_to_data_count[task_id] = task_to_data_count.get(task_id, 0) + 1
        self.data_to_task_node = data_to_task_node
        self.task_to_data_count = task_to_data_count
        self.level_parent_ids = tuple(tuple(node_id for node_id, depth in enumerate(depths) if depth == level) for level in range(TAXONOMY_DIMENSION))
        self.context_projection = nn.Linear(d_model, d_model, bias=False)
        self.child_labels = nn.Embedding(self.node_count, d_model)
        self.parent_labels = nn.Embedding(self.node_count, d_model)
        self.output_bias = nn.Parameter(torch.zeros(self.node_count))
        self.scale = math.sqrt(float(d_model))
        self.task_fingerprint = vocabulary.task_fingerprint
        self.data_identity_fingerprint = vocabulary.data_identity_fingerprint

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = self.context_projection(hidden_states)
        parent_labels = self.parent_labels(self.parents)
        node_features = self.child_labels.weight + parent_labels
        return torch.matmul(context, node_features.transpose(0, 1)) / self.scale + self.output_bias

    def target_paths(self, terminal_node_ids: torch.Tensor) -> torch.Tensor:
        if torch.any(terminal_node_ids.lt(0)) or torch.any(terminal_node_ids.ge(self.node_count)):
            raise ValueError("taxonomy target node is outside the data task vocabulary")
        return self.path_nodes[terminal_node_ids.long()]

    def edge_negative_log_probs(self, logits: torch.Tensor, target_paths: torch.Tensor) -> torch.Tensor:
        if logits.shape[-1] != self.node_count or tuple(target_paths.shape[-1:]) != (TAXONOMY_DIMENSION,):
            raise ValueError("taxonomy logits and target paths have incompatible shapes")
        if tuple(logits.shape[:-1]) != tuple(target_paths.shape[:-1]):
            raise ValueError("taxonomy logits and target paths must share leading dimensions")
        result = logits.new_zeros(target_paths.shape)
        for level in range(TAXONOMY_DIMENSION):
            target = target_paths[..., level]
            valid = target.ge(0)
            if not bool(valid.any()):
                continue
            if level == 0:
                parent = torch.zeros_like(target)
            else:
                parent = target_paths[..., level - 1]
                if bool((valid & parent.lt(0)).any()):
                    raise ValueError(f"taxonomy target has a valid level {level} without a valid parent")
            level_result = logits.new_zeros(target.shape)
            processed = torch.zeros_like(valid)
            for parent_value in torch.unique(parent[valid]).detach().cpu().tolist():
                parent_id = int(parent_value)
                if parent_id < 0 or parent_id >= self.node_count:
                    raise ValueError(f"taxonomy target has an invalid parent node {parent_id} at level {level}")
                group_mask = valid & parent.eq(parent_id)
                if bool((processed & group_mask).any()):
                    raise RuntimeError(f"taxonomy target edge group overlaps at level {level}, parent {parent_id}")
                processed = processed | group_mask
                child_ids = self.child_ids[parent_id]
                if not child_ids:
                    raise ValueError(f"taxonomy target parent {parent_id} has no legal children at level {level}")
                candidate = torch.tensor(child_ids, dtype=torch.long, device=logits.device)
                group_target = target[group_mask]
                matches = candidate.unsqueeze(0).eq(group_target.unsqueeze(1))
                match_count = matches.sum(dim=1)
                if bool(match_count.ne(1).any()):
                    raise ValueError(f"taxonomy target node does not belong to exactly one legal child of parent {parent_id} at level {level}")
                local_target = matches.to(dtype=torch.long).argmax(dim=1)
                local_log_probs = F.log_softmax(logits[group_mask][:, candidate], dim=-1)
                group_nll = -local_log_probs.gather(1, local_target.unsqueeze(1)).squeeze(1)
                level_result = level_result.masked_scatter(group_mask, group_nll)
            if bool((processed != valid).any()):
                raise RuntimeError(f"taxonomy target edges were not assigned exactly once at level {level}")
            result = result + F.pad(level_result.unsqueeze(-1), (level, TAXONOMY_DIMENSION - level - 1))
        return result

    def visible_candidate_masks(self, model_inputs: Mapping[str, torch.Tensor], positions: torch.Tensor) -> torch.Tensor:
        required = ("data_taxon_ids", "input_mask")
        missing = [key for key in required if key not in model_inputs]
        if missing:
            raise ValueError(f"model inputs lack identity fields required for candidate filtering: {missing}")
        return build_visible_identity_candidate_mask(
            model_inputs["data_taxon_ids"],
            model_inputs.get("task_node_id"),
            model_inputs["input_mask"],
            positions,
            node_count=self.node_count,
            leaf_nodes=self.leaf_nodes,
            depths=self.depths,
            data_to_task_node=self.data_to_task_node,
            task_to_data_count=self.task_to_data_count,
        )

    def _terminal_log_scores(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[-1] != self.node_count:
            raise ValueError("taxonomy logits do not match the data task vocabulary")
        scores = logits.new_full(logits.shape, float("-inf"))
        parent_scores = logits.new_full(logits.shape, float("-inf"))
        parent_scores[..., 0] = 0.0
        for level in range(TAXONOMY_DIMENSION):
            next_scores = logits.new_full(logits.shape, float("-inf"))
            for parent_id in self.level_parent_ids[level]:
                child_ids = self.child_ids[parent_id]
                candidate = torch.tensor(child_ids, dtype=torch.long, device=logits.device)
                local_log_probs = F.log_softmax(logits[..., candidate], dim=-1)
                next_scores[..., candidate] = parent_scores[..., parent_id].unsqueeze(-1) + local_log_probs
            terminal_ids = torch.nonzero(self.leaf_nodes & self.depths.eq(level + 1), as_tuple=False).flatten()
            if terminal_ids.numel():
                scores[..., terminal_ids] = next_scores[..., terminal_ids]
            parent_scores = next_scores
        return scores

    @torch.no_grad()
    def decode_topk(self, logits: torch.Tensor, k: int = 5, candidate_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if k < 1:
            raise ValueError("top-k must be positive")
        terminal_scores = self._terminal_log_scores(logits)
        leaf_ids = torch.nonzero(self.leaf_nodes, as_tuple=False).flatten().to(logits.device)
        if leaf_ids.numel() == 0:
            raise ValueError("data task vocabulary contains no legal terminal path")
        if candidate_mask is not None:
            if candidate_mask.shape != logits.shape or candidate_mask.dtype != torch.bool:
                raise ValueError("taxonomy candidate mask must match logits and be boolean")
            legal = candidate_mask[..., leaf_ids]
            if not bool(legal.any(dim=-1).all()):
                raise ValueError("taxonomy candidate filtering left a sample without a legal terminal path")
            terminal_scores = terminal_scores.masked_fill(~candidate_mask, float("-inf"))
        k = min(int(k), int(leaf_ids.numel()))
        values, indices = torch.topk(terminal_scores[..., leaf_ids], k=k, dim=-1)
        terminal_ids = leaf_ids[indices]
        return self.path_nodes[terminal_ids], self.depths[terminal_ids], values

    @torch.no_grad()
    def decode(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        paths, depths, _values = self.decode_topk(logits, k=1)
        return paths[..., 0, :], depths[..., 0]

    @torch.no_grad()
    def greedy_decode(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if logits.shape[-1] != self.node_count:
            raise ValueError("taxonomy logits do not match the data task vocabulary")
        predicted = torch.full(logits.shape[:-1] + (TAXONOMY_DIMENSION,), -1, dtype=torch.long, device=logits.device)
        parent = torch.zeros(logits.shape[:-1], dtype=torch.long, device=logits.device)
        active = torch.ones(logits.shape[:-1], dtype=torch.bool, device=logits.device)
        for level in range(TAXONOMY_DIMENSION):
            selected = torch.full_like(parent, -1)
            active_parent_ids = torch.unique(parent[active]).tolist() if bool(active.any()) else []
            for parent_id in active_parent_ids:
                child_ids = self.child_ids[int(parent_id)]
                if not child_ids:
                    continue
                rows = active & parent.eq(int(parent_id))
                candidate = torch.tensor(child_ids, dtype=torch.long, device=logits.device)
                choice = logits[rows][:, candidate].argmax(dim=-1)
                selected[rows] = candidate[choice]
            predicted[..., level] = selected
            active &= selected.ge(0)
            parent = torch.where(selected.ge(0), selected, torch.zeros_like(selected))
        return predicted, predicted.ge(0).sum(dim=-1)


class MVMHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.network(hidden_states).squeeze(-1)
