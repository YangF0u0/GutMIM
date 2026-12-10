"""Three-branch gated fusion with fixed participation for real tokens."""
from __future__ import annotations
from typing import Any
import torch
import torch.nn as nn
from gutmim.embeddings import AbundanceProjection, CooccurrenceProjection, TaxonomyProjection


class GatedFusion(nn.Module):
    def __init__(self, cfg, *, pool_manifest: str, taxonomy_asset: str, data_task_vocabulary: str, cooccurrence_asset: str):
        super().__init__()
        self.cfg = cfg
        d_model = int(cfg.d_model)
        self.taxonomy = TaxonomyProjection(pool_manifest, taxonomy_asset, data_task_vocabulary, d_model)
        self.cooccurrence = CooccurrenceProjection(pool_manifest, cooccurrence_asset, d_model)
        self.abundance = AbundanceProjection(d_model)
        self.branch_names = ("cooccurrence", "taxonomy", "abundance")
        self.mask_vectors = nn.ParameterDict({name: nn.Parameter(torch.zeros(d_model)) for name in self.branch_names})
        for value in self.mask_vectors.values():
            nn.init.normal_(value, std=0.02)
        self.branch_norms = nn.ModuleDict({name: nn.LayerNorm(d_model) for name in self.branch_names})
        self.gate = nn.Sequential(nn.Linear(3 * d_model, cfg.gate_hidden_dim), nn.GELU(), nn.Dropout(cfg.gate_dropout), nn.Linear(cfg.gate_hidden_dim, 3))
        self.fused_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        self.asset_fingerprints = {
            "taxonomy_pool": self.taxonomy.pool_fingerprint, "taxonomy_reference": self.taxonomy.reference_sha256,
            "taxonomy_encoder": self.taxonomy.encoder_fingerprint, "data_task_vocabulary": self.taxonomy.data_task_fingerprint,
            "data_identity_registry": self.taxonomy.data_identity_fingerprint, "cooccurrence_asset": self.cooccurrence.prior.asset_fingerprint,
            "cooccurrence_corpus": self.cooccurrence.prior.corpus_fingerprint, "cooccurrence_vocabulary": self.cooccurrence.prior.vocabulary_fingerprint,
            "cooccurrence_pool": self.cooccurrence.prior.pool_fingerprint,
        }

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        return self.forward_with_branches(batch, active_branches=None)

    def forward_with_branches(self, batch: dict[str, Any], active_branches: tuple[str, ...] | None) -> dict[str, torch.Tensor]:
        if active_branches is None:
            return self._forward_full(batch)
        active = tuple(active_branches)
        if set(active).difference(self.branch_names) or not active or len(set(active)) != len(active):
            raise ValueError(f"active_branches must be a non-empty subset of {self.branch_names}: {active}")
        return self._forward_ablation(batch, frozenset(active))

    def _forward_full(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        real = batch["input_mask"].bool() & batch["token_ids"].ne(0)
        task_masks = {"cooccurrence": batch.get("cooccurrence_task_mask", torch.zeros_like(real)), "taxonomy": batch.get("taxonomy_task_mask", torch.zeros_like(real)), "abundance": batch.get("abundance_task_mask", torch.zeros_like(real))}
        cooccurrence, cooccurrence_audit = self.cooccurrence.forward_with_audit(batch)
        taxonomy, taxonomy_audit = self.taxonomy.forward_with_audit(batch)
        raw = {"cooccurrence": cooccurrence, "taxonomy": taxonomy, "abundance": self.abundance(batch["abund_vals"])}
        branches = []
        for name in self.branch_names:
            masked = task_masks[name].bool() & real
            branches.append(torch.where(masked.unsqueeze(-1), self.mask_vectors[name].view(1, 1, -1), self.branch_norms[name](raw[name])))
        stack = torch.stack(branches, dim=2)
        logits = self.gate(torch.cat(branches, dim=-1))
        weights = torch.softmax(logits / self.cfg.gate_temperature, dim=-1)
        epsilon = float(self.cfg.gate_min_weight)
        weights = (1 - 3 * epsilon) * weights + epsilon
        weights = weights * real.unsqueeze(-1).to(stack.dtype)
        fused = self.fused_norm((stack * weights.unsqueeze(-1)).sum(dim=2))
        output = self.dropout(fused) * real.unsqueeze(-1).to(fused.dtype)
        return {"token_emb": output, "attention_mask": real, "gate_weights": weights, "prior_audit": {"taxonomy": taxonomy_audit, "cooccurrence": cooccurrence_audit}}

    def _forward_ablation(self, batch: dict[str, Any], active: frozenset[str]) -> dict[str, torch.Tensor]:
        real = batch["input_mask"].bool() & batch["token_ids"].ne(0)
        task_masks = {"cooccurrence": batch.get("cooccurrence_task_mask", torch.zeros_like(real)), "taxonomy": batch.get("taxonomy_task_mask", torch.zeros_like(real)), "abundance": batch.get("abundance_task_mask", torch.zeros_like(real))}
        raw: dict[str, torch.Tensor] = {}
        audits: dict[str, Any] = {}
        if "cooccurrence" in active:
            raw["cooccurrence"], audits["cooccurrence"] = self.cooccurrence.forward_with_audit(batch)
        if "taxonomy" in active:
            raw["taxonomy"], audits["taxonomy"] = self.taxonomy.forward_with_audit(batch)
        if "abundance" in active:
            raw["abundance"] = self.abundance(batch["abund_vals"])
        branches = []
        zero = torch.zeros((*batch["abund_vals"].shape, self.cfg.d_model), dtype=batch["abund_vals"].dtype, device=batch["abund_vals"].device)
        for name in self.branch_names:
            if name not in active:
                branches.append(zero)
                continue
            masked = task_masks[name].bool() & real
            branches.append(torch.where(masked.unsqueeze(-1), self.mask_vectors[name].view(1, 1, -1), self.branch_norms[name](raw[name])))
        stack = torch.stack(branches, dim=2)
        logits = self.gate(torch.cat(branches, dim=-1))
        weights = torch.softmax(logits / self.cfg.gate_temperature, dim=-1)
        epsilon = float(self.cfg.gate_min_weight)
        weights = (1 - 3 * epsilon) * weights + epsilon
        branch_mask = torch.tensor([name in active for name in self.branch_names], dtype=weights.dtype, device=weights.device).view(1, 1, -1)
        weights = weights * branch_mask
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).eps)
        weights = weights * real.unsqueeze(-1).to(stack.dtype)
        fused = self.fused_norm((stack * weights.unsqueeze(-1)).sum(dim=2))
        output = self.dropout(fused) * real.unsqueeze(-1).to(fused.dtype)
        return {"token_emb": output, "attention_mask": real, "gate_weights": weights, "prior_audit": audits}
