"""Frozen reference/co-occurrence tables and trainable data-identity adapters."""
from __future__ import annotations

from pathlib import Path
import json

import torch
import torch.nn as nn

from gutmim.prior_lookup import HierarchicalPriorLookup
from gutmim.taxonomy import IDENTITY_CONTRACT, TaxonomyPool, TaskVocabulary, sha256_file


class FrozenCooccurrence(nn.Module):
    def __init__(self, pool_manifest: str | Path, asset_path: str | Path):
        super().__init__()
        pool = TaxonomyPool.load(pool_manifest)
        path = Path(asset_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"co-occurrence asset is required: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("schema") != "gutmim.cooccurrence_encoder":
            raise ValueError("co-occurrence asset schema is not the current data-identity format")
        if payload.get("identity_contract") != pool.identity_contract:
            raise ValueError("co-occurrence identity contract is invalid")
        if payload.get("pool_fingerprint") != pool.pool_fingerprint or payload.get("reference_sha256") != pool.reference_sha256 or payload.get("parser_fingerprint") != pool.parser_fingerprint:
            raise ValueError("co-occurrence asset does not match the supplied reference pool")
        keys = payload.get("data_taxon_keys")
        table = payload.get("embeddings")
        available = payload.get("available")
        ids = payload.get("cooccurrence_ids")
        if not isinstance(keys, list) or not isinstance(ids, list) or ids != [0] + list(range(1, len(keys) + 1)) or not isinstance(table, torch.Tensor) or table.shape != (len(keys) + 1, 128):
            raise ValueError("co-occurrence vocabulary and table shape are invalid")
        if not isinstance(available, torch.Tensor) or available.shape != (len(keys) + 1,) or bool(available[0]) or torch.any(table[0] != 0):
            raise ValueError("co-occurrence row zero must be unavailable and exactly zero")
        self.asset_fingerprint = sha256_file(path)
        self.corpus_fingerprint = str(payload.get("corpus_fingerprint", ""))
        self.vocabulary_fingerprint = str(payload.get("vocabulary_fingerprint", ""))
        self.key_to_id = {str(key): index + 1 for index, key in enumerate(keys)}
        self.register_buffer("table", table.float(), persistent=False)
        self.register_buffer("available", available.bool(), persistent=False)
        self.pool_fingerprint = pool.pool_fingerprint

    def forward(self, ids: torch.Tensor, available: torch.Tensor) -> torch.Tensor:
        return self.forward_with_audit(ids, available)[0]

    def forward_with_audit(self, ids: torch.Tensor, available: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        rows = ids.to(self.table.device, dtype=torch.long)
        requested = available.to(self.table.device).bool()
        if torch.any(rows < 0) or torch.any(rows >= self.table.shape[0]):
            raise ValueError("co-occurrence ID is outside the frozen identity vocabulary")
        usable = requested & self.available[rows] & rows.gt(0)
        values = self.table[rows] * usable.unsqueeze(-1).to(self.table.dtype)
        mode = usable.long()
        depth = usable.long()
        count = usable.long()
        return values, {"mode": mode, "depth": depth, "candidate_count": count}


class FrozenTaxonomy(nn.Module):
    def __init__(self, pool_manifest: str | Path, encoder_asset: str | Path):
        super().__init__()
        self.pool = TaxonomyPool.load(pool_manifest)
        path = Path(encoder_asset).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"taxonomy encoder asset is required: {path}")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("schema") != "gutmim.taxonomy_encoder":
            raise ValueError("taxonomy encoder asset schema is not canonical")
        if payload.get("pool_fingerprint") != self.pool.pool_fingerprint or payload.get("reference_sha256") != self.pool.reference_sha256 or payload.get("parser_fingerprint") != self.pool.parser_fingerprint:
            raise ValueError("taxonomy encoder does not match the supplied reference pool")
        table = payload.get("node_embeddings")
        if not isinstance(table, torch.Tensor) or table.shape != (self.pool.node_count, 128) or torch.any(table[0] != 0):
            raise ValueError("taxonomy encoder table has invalid shape or root row")
        self.encoder_fingerprint = sha256_file(path)
        self.reference_sha256 = self.pool.reference_sha256
        self.register_buffer("table", table.float(), persistent=False)
        raw_available = table.abs().sum(dim=-1).gt(0)
        self.lookup = HierarchicalPriorLookup(self.pool, self.table, list(range(self.pool.node_count)), raw_available)

    def forward(self, reference_anchor_id: torch.Tensor, reference_match_depth: torch.Tensor) -> torch.Tensor:
        return self.forward_with_audit(reference_anchor_id, reference_match_depth)[0]

    def forward_with_audit(self, reference_anchor_id: torch.Tensor, reference_match_depth: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        anchors = reference_anchor_id.to(self.table.device, dtype=torch.long)
        depths = reference_match_depth.to(self.table.device, dtype=torch.long)
        if torch.any(anchors < 0) or torch.any(anchors >= self.table.size(0)):
            raise ValueError("reference anchor ID is outside the pool")
        if torch.any(depths < 0) or torch.any(depths > 6):
            raise ValueError("reference match depth is outside the model levels")
        levels = torch.arange(6, device=depths.device).view(1, 1, -1)
        mask = levels.lt(depths.unsqueeze(-1))
        if torch.any(depths.gt(0) & anchors.eq(0)):
            raise ValueError("a positive reference match depth requires a non-root anchor")
        values, audit = self.lookup.resolve_nodes(anchors, mask)
        return values, audit


class DataIdentityResidual(nn.Module):
    def __init__(self, residual_vocab_size: int, output_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(int(residual_vocab_size) + 1, output_dim, padding_idx=0)
        nn.init.zeros_(self.embedding.weight)

    def forward(self, residual_ids: torch.Tensor) -> torch.Tensor:
        ids = residual_ids.long()
        if torch.any(ids < 0) or torch.any(ids >= self.embedding.num_embeddings):
            raise ValueError("data residual ID is outside the frozen train identity vocabulary")
        return self.embedding(ids)


class TaxonomyProjection(nn.Module):
    def __init__(self, pool_manifest: str | Path, encoder_asset: str | Path, task_vocabulary_manifest: str | Path, output_dim: int):
        super().__init__()
        self.prior = FrozenTaxonomy(pool_manifest, encoder_asset)
        task_vocabulary = TaskVocabulary.load(task_vocabulary_manifest)
        self.pool_fingerprint = self.prior.pool.pool_fingerprint
        self.reference_sha256 = self.prior.reference_sha256
        self.encoder_fingerprint = self.prior.encoder_fingerprint
        self.data_task_fingerprint = task_vocabulary.task_fingerprint
        self.data_identity_fingerprint = task_vocabulary.data_identity_fingerprint
        self.projection = nn.Linear(128, output_dim)
        self.residual = DataIdentityResidual(task_vocabulary.residual_vocab_size, output_dim)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.forward_with_audit(batch)[0]

    def forward_with_audit(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        values, audit = self.prior.forward_with_audit(batch["reference_anchor_id"], batch["reference_match_depth"])
        ref_available = batch["reference_match_depth"].gt(0).unsqueeze(-1).to(values.dtype)
        prior_values = self.projection(values) * ref_available
        residual = self.residual(batch["data_residual_ids"])
        return prior_values + residual, audit


class CooccurrenceProjection(nn.Module):
    def __init__(self, pool_manifest: str | Path, asset_path: str | Path, output_dim: int):
        super().__init__()
        self.prior = FrozenCooccurrence(pool_manifest, asset_path)
        self.projection = nn.Linear(128, output_dim)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.forward_with_audit(batch)[0]

    def forward_with_audit(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        values, audit = self.prior.forward_with_audit(batch["cooccurrence_id"], batch["co_available"])
        usable = batch["co_available"].bool().unsqueeze(-1).to(values.dtype)
        return self.projection(values) * usable, audit


class AbundanceProjection(nn.Module):
    def __init__(self, output_dim: int):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(1, output_dim), nn.ReLU(), nn.Linear(output_dim, output_dim))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values.float().unsqueeze(-1))
