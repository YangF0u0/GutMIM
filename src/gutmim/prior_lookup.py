"""Cached, path-aware retrieval from frozen raw prior tables."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn

from gutmim.taxonomy import TAXONOMY_DIMENSION, TaxonomyPool


@dataclass(frozen=True)
class RetrievalAudit:
    mode: str
    depth: int
    candidate_count: int


class HierarchicalPriorLookup(nn.Module):
    """Resolve every reference path once, then index cached results in forward.

    The raw table is the only source used for aggregation.  A query first
    checks its complete path, then the nearest available descendant level, and
    finally repeats those checks for each parent path down to domain.  The
    resolver never compares bare labels and never crosses a domain boundary.
    """

    _MODE_IDS = {"zero": 0, "exact": 1, "descendant": 2, "parent_exact": 3, "parent_descendant": 4}

    def __init__(
        self,
        pool: TaxonomyPool,
        raw_table: torch.Tensor,
        raw_reference_node_ids: Sequence[int],
        raw_available: torch.Tensor,
    ) -> None:
        super().__init__()
        if raw_table.ndim != 2 or raw_table.shape[1] != 128:
            raise ValueError("frozen prior table must have shape [N, 128]")
        if len(raw_reference_node_ids) != raw_table.shape[0] or raw_available.shape != (raw_table.shape[0],):
            raise ValueError("prior path metadata must align with the raw table")
        self.pool = pool
        raw_table = raw_table.float().contiguous()
        self.raw_reference_node_ids = tuple(int(value) for value in raw_reference_node_ids)
        self.register_buffer("raw_table", raw_table, persistent=False)
        self.register_buffer("raw_available", raw_available.bool().contiguous(), persistent=False)
        self.register_buffer("raw_reference_nodes", torch.tensor(self.raw_reference_node_ids, dtype=torch.long), persistent=False)
        if any(value < 0 or value >= pool.node_count for value in self.raw_reference_node_ids):
            raise ValueError("prior path metadata contains a reference node outside the pool")
        self._raw_rows_by_node: dict[int, list[int]] = {}
        for row, node_id in enumerate(self.raw_reference_node_ids):
            if bool(self.raw_available[row]):
                self._raw_rows_by_node.setdefault(node_id, []).append(row)
        self._raw_rows_by_prefix_depth: dict[tuple[tuple[int, ...], int], list[int]] = {}
        for node_id, rows in self._raw_rows_by_node.items():
            path = self._path_nodes(node_id)
            for prefix_depth in range(1, len(path) + 1):
                key = (path[:prefix_depth], len(path))
                self._raw_rows_by_prefix_depth.setdefault(key, []).extend(rows)
        node_vectors, node_modes, node_depths, node_counts = self._build_node_cache()
        prefix_nodes = torch.zeros((pool.node_count, TAXONOMY_DIMENSION + 1), dtype=torch.long)
        path_depths = torch.zeros(pool.node_count, dtype=torch.long)
        for node_id in range(1, pool.node_count):
            path = self._path_nodes(node_id)
            path_depths[node_id] = len(path)
            prefix_nodes[node_id, 1 : len(path) + 1] = torch.tensor(path, dtype=torch.long)
        self.register_buffer("node_vectors", node_vectors, persistent=False)
        self.register_buffer("node_modes", node_modes, persistent=False)
        self.register_buffer("node_depths", node_depths, persistent=False)
        self.register_buffer("node_counts", node_counts, persistent=False)
        self.register_buffer("prefix_nodes", prefix_nodes, persistent=False)
        self.register_buffer("path_depths", path_depths, persistent=False)

    def _path_nodes(self, node_id: int) -> tuple[int, ...]:
        values = tuple(value for value in self.pool.path_node_ids(int(node_id)) if value >= 0)
        return values

    def _aggregate_rows(self, rows: Sequence[int]) -> torch.Tensor:
        # Rows are always raw rows; first collapse duplicate identities inside a
        # node, then give each distinct node at the selected level equal weight.
        by_node: dict[int, list[int]] = {}
        for row in rows:
            by_node.setdefault(self.raw_reference_node_ids[int(row)], []).append(int(row))
        node_vectors = [self.raw_table[node_rows].mean(dim=0) for node_rows in by_node.values()]
        return torch.stack(node_vectors, dim=0).mean(dim=0)

    def _candidate_node_count(self, rows: Sequence[int]) -> int:
        return len({self.raw_reference_node_ids[int(row)] for row in rows})

    def _raw_rows_at_or_below(self, prefix: tuple[int, ...], depth: int) -> list[int]:
        return self._raw_rows_by_prefix_depth.get((prefix, depth), [])

    def _resolve_path(self, query_node_id: int, *, direct_row: int | None = None) -> tuple[torch.Tensor, RetrievalAudit]:
        path = self._path_nodes(query_node_id)
        if not path:
            return torch.zeros(128, dtype=self.raw_table.dtype), RetrievalAudit("zero", 0, 0)

        # A canonical row is a more specific exact identity for the
        # co-occurrence branch. It is used only when its raw vector is valid.
        if direct_row is not None and 0 <= direct_row < self.raw_table.shape[0] and bool(self.raw_available[direct_row]):
            direct_node = self.raw_reference_node_ids[direct_row]
            if self._path_nodes(direct_node) == path:
                return self.raw_table[direct_row], RetrievalAudit("exact", len(path), 1)

        for query_depth in range(len(path), 0, -1):
            prefix = path[:query_depth]
            exact_node = prefix[-1]
            exact_rows = self._raw_rows_by_node.get(exact_node, [])
            if exact_rows:
                mode = "exact" if query_depth == len(path) else "parent_exact"
                return self._aggregate_rows(exact_rows), RetrievalAudit(mode, query_depth, self._candidate_node_count(exact_rows))
            for descendant_depth in range(query_depth + 1, TAXONOMY_DIMENSION + 1):
                rows = self._raw_rows_at_or_below(prefix, descendant_depth)
                if rows:
                    mode = "descendant" if query_depth == len(path) else "parent_descendant"
                    return self._aggregate_rows(rows), RetrievalAudit(mode, descendant_depth, self._candidate_node_count(rows))
        return torch.zeros(128, dtype=self.raw_table.dtype), RetrievalAudit("zero", 0, 0)

    def _build_node_cache(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        vectors = torch.zeros((self.pool.node_count, 128), dtype=self.raw_table.dtype)
        modes = torch.zeros(self.pool.node_count, dtype=torch.long)
        depths = torch.zeros(self.pool.node_count, dtype=torch.long)
        counts = torch.zeros(self.pool.node_count, dtype=torch.long)
        for node_id in range(1, self.pool.node_count):
            vector, audit = self._resolve_path(node_id)
            vectors[node_id] = vector
            modes[node_id] = self._MODE_IDS[audit.mode]
            depths[node_id] = audit.depth
            counts[node_id] = audit.candidate_count
        return vectors, modes, depths, counts

    def effective_node_ids(self, node_ids: torch.Tensor, level_mask: torch.Tensor | None = None) -> torch.Tensor:
        ids = node_ids.to(self.node_vectors.device, dtype=torch.long)
        if torch.any(ids < 0) or torch.any(ids >= self.node_vectors.shape[0]):
            raise ValueError("reference node ID is outside the taxonomy pool")
        if level_mask is not None:
            depths = level_mask.to(self.node_vectors.device).bool().sum(dim=-1)
            if torch.any(depths > self.path_depths[ids]):
                raise ValueError("taxonomy level mask is deeper than its reference node path")
            ids = self.prefix_nodes[ids].gather(-1, depths.unsqueeze(-1)).squeeze(-1)
        return ids

    def resolve_nodes(self, node_ids: torch.Tensor, level_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        ids = self.effective_node_ids(node_ids, level_mask)
        return self.node_vectors[ids], {
            "mode": self.node_modes[ids],
            "depth": self.node_depths[ids],
            "candidate_count": self.node_counts[ids],
        }

    def resolve_rows_or_nodes(
        self,
        row_ids: torch.Tensor,
        row_available: torch.Tensor,
        node_ids: torch.Tensor,
        level_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        rows = row_ids.to(self.raw_table.device, dtype=torch.long)
        nodes = node_ids.to(self.raw_table.device, dtype=torch.long)
        available = row_available.to(self.raw_table.device).bool()
        if torch.any(rows < 0) or torch.any(rows >= self.raw_table.shape[0]):
            raise ValueError("co-occurrence ID is outside the frozen vocabulary")
        if torch.any(nodes < 0) or torch.any(nodes >= self.pool.node_count):
            raise ValueError("reference node ID is outside the taxonomy pool")
        effective_nodes = self.effective_node_ids(nodes, level_mask)
        vectors, audit = self.resolve_nodes(effective_nodes)
        use_direct = available & self.raw_available[rows] & self.raw_reference_nodes[rows].eq(effective_nodes)
        if use_direct.any():
            direct_rows = rows[use_direct]
            vectors = vectors.clone()
            vectors[use_direct] = self.raw_table[direct_rows]
            for key, value in audit.items():
                audit[key] = value.clone()
            audit["mode"][use_direct] = self._MODE_IDS["exact"]
            audit["depth"][use_direct] = torch.tensor(
                [len(self._path_nodes(self.raw_reference_node_ids[int(row)])) for row in direct_rows],
                dtype=torch.long,
                device=audit["depth"].device,
            )
            audit["candidate_count"][use_direct] = 1
        return vectors, audit

def mode_name(mode_id: int) -> str:
    for name, value in HierarchicalPriorLookup._MODE_IDS.items():
        if value == int(mode_id):
            return name
    return "unknown"
