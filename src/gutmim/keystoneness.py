"""Attention-based candidate ranking and named gate allocation."""
from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
import torch
from gutmim.artifacts import write_json
from gutmim.attention import PerformerAttentionCollector, member_importance
from gutmim.decomposition import SOURCES, components_from_named_gates
from gutmim.modeling import GutMIMModel
from gutmim.processing import GutMIMProcessor

RANKS = ("domain", "phylum", "class", "order", "family", "genus")

def validate_rows(rows):
    totals = {}
    for row in rows:
        values = [row["K"]] + [row["C_"+source] for source in SOURCES]
        if any(not math.isfinite(value) or value < -1e-8 for value in values):
            raise ValueError("keystoneness and components must be finite and nonnegative")
        if not math.isclose(sum(values[1:]), values[0], rel_tol=1e-5, abs_tol=1e-6):
            raise ValueError("source allocations do not conserve K")
        totals[row["sample_id"]] = totals.get(row["sample_id"], 0.0) + values[0]
    if not totals or any(not math.isclose(value, 1.0, rel_tol=1e-5, abs_tol=1e-5) for value in totals.values()):
        raise ValueError("K must sum to one within each sample")

@dataclass
class KeystonenessResult:
    rows: list
    sample_audit: list
    metadata: dict

    def rank(self, *, top_k=None):
        if top_k is not None and (isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1):
            raise ValueError("top_k must be a positive integer or None")
        grouped = {}
        for row in self.rows:
            grouped.setdefault(row["sample_id"], []).append(row)
        ranked = []
        for sample_id, values in grouped.items():
            values = sorted(values, key=lambda row: (-row["K"], row["taxon_key"]))
            if top_k is not None:
                values = values[:top_k]
            ranked.extend(dict(row, ranking_position=index+1) for index, row in enumerate(values))
        return ranked

    def aggregate(self, *, rank="genus"):
        if rank not in RANKS or self.metadata.get("aggregation_level") != "token":
            raise ValueError("aggregate a token-level result to one of the six taxonomy ranks")
        depth = RANKS.index(rank) + 1
        grouped = {}
        for row in self.rows:
            known = len(row["reference_path"]) >= depth
            key = "reference:" + str(row["reference_node_path"][depth-1]) if known else "unresolved:" + row["taxon_key"]
            identity = (row["sample_id"], key)
            if identity not in grouped:
                grouped[identity] = {"sample_id": row["sample_id"], "taxon_key": key,
                    "reference_path": row["reference_path"][:depth] if known else row["reference_path"],
                    "reference_node_path": row["reference_node_path"][:depth] if known else row["reference_node_path"],
                    "resolved_at_rank": known, "token_keys": [], "K": 0.0,
                    **{"C_"+source: 0.0 for source in SOURCES},
                    "cooccurrence_available_token_count":0, "taxonomy_prior_available_token_count":0,
                    "identity_residual_available_token_count":0}
            result = grouped[identity]
            result["token_keys"].extend(row["token_keys"])
            for name in ("K", *("C_"+source for source in SOURCES), "cooccurrence_available_token_count",
                         "taxonomy_prior_available_token_count", "identity_residual_available_token_count"):
                result[name] += row[name]
        rows = list(grouped.values())
        for row in rows:
            for source in SOURCES:
                row["gate_"+source] = row["C_"+source] / row["K"] if row["K"] else 0.0
        validate_rows(rows)
        return KeystonenessResult(rows, self.sample_audit, dict(self.metadata, aggregation_level=rank))

    def save(self, path, *, top_k=None):
        path = Path(path)
        if path.exists():
            raise FileExistsError("score output already exists")
        write_json(path, {"metadata": dict(self.metadata, top_k=top_k), "sample_audit":self.sample_audit,
                          "scores":self.rank(top_k=top_k)})

class GutMIMKeystoneness:
    def __init__(self, model, processor, *, batch_size=4, layers=None):
        from gutmim.tasks import _TaskModel
        if isinstance(model, _TaskModel):
            model = model.base_model
        if not isinstance(model, GutMIMModel):
            raise TypeError("provide a GutMIM backbone or a supported fine-tuned task model")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be positive")
        if processor.processing["max_length"] > model.config.max_len:
            raise ValueError("processor sequence limit exceeds the model")
        if any(processor.asset_fingerprints.get(name) != model.asset_fingerprints.get(name)
               for name in ("taxonomy_pool", "taxonomy_encoder", "data_task_vocabulary", "cooccurrence_asset")):
            raise ValueError("processor and model must use identical frozen assets")
        if model.active_branches is not None:
            raise ValueError("K/C decomposition requires the full three-branch model")
        self.model, self.processor = model, processor
        self.batch_size, self.layers = batch_size, layers

    @classmethod
    def from_pretrained(cls, directory, *, model_kind="backbone", device="cpu", batch_size=4, layers=None, max_length=None):
        from gutmim.tasks import GutMIMForClassification, GutMIMForRegression
        directory = Path(directory)
        if model_kind == "backbone":
            model = GutMIMModel.from_pretrained(directory, device=device)
            assets = directory
        elif model_kind in {"classification", "regression"}:
            task_class = GutMIMForClassification if model_kind == "classification" else GutMIMForRegression
            model = task_class.from_finetuned(directory, device=device)
            assets = directory / "backbone"
        else:
            raise ValueError("model_kind must be backbone, classification, or regression")
        processor = GutMIMProcessor.from_pretrained(assets, max_length=max_length)
        return cls(model, processor, batch_size=batch_size, layers=layers)

    @torch.inference_mode()
    def score(self, *, abundance, taxonomy):
        from collections.abc import Mapping
        if not isinstance(abundance, Mapping) or not abundance:
            raise ValueError("abundance must be a nonempty sample mapping")
        sample_ids = list(abundance)
        rows, audits, layer_names = [], [], ()
        flags = [(module, module.training) for module in self.model.modules()]
        device = next(self.model.parameters()).device
        self.model.eval()
        try:
            for start in range(0, len(sample_ids), self.batch_size):
                ids = sample_ids[start:start+self.batch_size]
                batch = self.processor(abundance={key:abundance[key] for key in ids}, taxonomy=taxonomy).to(device)
                with PerformerAttentionCollector(self.model, layers=self.layers) as collector:
                    output = self.model(batch.model_inputs)
                layer_names = collector.layer_names
                k = member_importance(collector.matrices, batch.model_inputs["input_mask"], batch.model_inputs["token_ids"]).cpu().numpy()
                gates = output["gate_weights"].cpu().numpy()
                valid = batch.model_inputs["input_mask"].cpu().numpy()
                branch_names = tuple(self.model.fusion.branch_names)
                components = components_from_named_gates(k, gates, branch_names, valid)
                for sample_index, sample_id in enumerate(batch.sample_ids):
                    keys = batch.token_keys[sample_index]
                    for position, key in enumerate(keys):
                        anchor = int(batch.model_inputs["reference_anchor_id"][sample_index,position])
                        node = self.processor.pool.nodes[anchor]
                        taxonomy_mode = output["prior_audit"]["taxonomy"]["mode"][sample_index,position]
                        rows.append({"sample_id":sample_id, "taxon_key":key, "token_keys":[key], "position":position,
                            "reference_path":list(node["labels"]), "reference_node_path":list(node["path_node_ids"]),
                            "K":float(k[sample_index,position]),
                            **{"gate_"+name:float(gates[sample_index,position,branch_names.index(name)]) for name in SOURCES},
                            **{"C_"+name:float(components[name][sample_index,position]) for name in SOURCES},
                            "cooccurrence_available_token_count":int(batch.model_inputs["co_available"][sample_index,position]),
                            "taxonomy_prior_available_token_count":int(taxonomy_mode > 0),
                            "identity_residual_available_token_count":int(batch.model_inputs["data_residual_ids"][sample_index,position] > 0)})
                    canonical_count = len({entry["token_key"] for entry in batch.audit[sample_index]})
                    audits.append({"sample_id":sample_id,"positive_feature_count":len(batch.audit[sample_index]),
                        "detected_canonical_count":canonical_count,"scored_token_count":len(keys),
                        "unscored_canonical_count":canonical_count-len(keys),
                        "K_sum":float(k[sample_index,:len(keys)].sum()),
                        "C_sum":float(sum(components[name][sample_index,:len(keys)].sum() for name in SOURCES))})
                del collector, output
        finally:
            for module, flag in flags:
                module.training = flag
        validate_rows(rows)
        return KeystonenessResult(rows,audits,{"definition":"mean incoming effective Performer attention, normalized within sample",
            "decomposition":"C_branch = K * named_gate_branch", "selected_layers":list(layer_names),
            "head_reduction":"mean", "aggregation_level":"token", "max_length":self.processor.processing["max_length"]})
