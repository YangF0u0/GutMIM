"""Canonical embedding -> backbone -> token heads composition."""
from __future__ import annotations
from typing import Any
import torch
import torch.nn as nn
from gutmim.backbone import Backbone
from gutmim.contracts import validate_model_inputs
from gutmim.fusion import GatedFusion
from gutmim.heads import MVMHead, TaxonomyPathHead


class GutMIMModel(nn.Module):
    def __init__(self, cfg, *, pool_manifest: str, taxonomy_asset: str, data_task_vocabulary: str, cooccurrence_asset: str):
        super().__init__()
        self.config = cfg
        self._bundle_root = None
        self.fusion = GatedFusion(cfg, pool_manifest=pool_manifest, taxonomy_asset=taxonomy_asset, data_task_vocabulary=data_task_vocabulary, cooccurrence_asset=cooccurrence_asset)
        self.backbone = Backbone(cfg)
        self.mtm = TaxonomyPathHead(cfg.d_model, data_task_vocabulary)
        self.mvm = MVMHead(cfg.d_model)
        self.active_branches: tuple[str, ...] | None = None

    @property
    def asset_fingerprints(self) -> dict[str, str]:
        values = dict(self.fusion.asset_fingerprints)
        values["data_task_fingerprint"] = self.mtm.task_fingerprint
        values["data_identity_fingerprint"] = self.mtm.data_identity_fingerprint
        return values

    def forward(self, model_inputs: dict[str, Any] | None = None, active_branches: tuple[str, ...] | None = None, **inputs) -> dict[str, Any]:
        if model_inputs is not None and inputs:
            raise ValueError("pass either model_inputs or keyword tensors")
        model_inputs = dict(inputs if model_inputs is None else model_inputs)
        validate_model_inputs(model_inputs)
        if active_branches is None:
            active_branches = self.active_branches
        fused = self.fusion.forward_with_branches(model_inputs, active_branches)
        encoded = self.backbone(fused)
        hidden = encoded["hidden_states"]
        taxonomy_mask = model_inputs.get("taxonomy_task_mask")
        if taxonomy_mask is None:
            taxonomy_mask = torch.zeros_like(encoded["input_mask"], dtype=torch.bool)
        taxonomy_positions = torch.nonzero(taxonomy_mask.bool() & encoded["input_mask"].bool(), as_tuple=False)
        taxonomy_logits = self.mtm(hidden[taxonomy_positions[:, 0], taxonomy_positions[:, 1]]) if taxonomy_positions.numel() else None
        taxonomy_candidate_masks = self.mtm.visible_candidate_masks(model_inputs, taxonomy_positions)
        return {
            "hidden_states": hidden,
            "input_mask": encoded["input_mask"],
            "taxonomy_logits": taxonomy_logits,
            "taxonomy_positions": taxonomy_positions,
            "taxonomy_candidate_masks": taxonomy_candidate_masks,
            "taxonomy_path_head": self.mtm,
            "abundance_prediction": self.mvm(hidden),
            "gate_weights": fused["gate_weights"],
            "prior_audit": fused["prior_audit"],
        }


    @classmethod
    def from_pretrained(cls, directory, *, device="cpu"):
        from gutmim.artifacts import read_json, validate_bundle
        from gutmim.configuration import GutMIMConfig
        from gutmim.taxonomy import TaskVocabulary
        root, _manifest = validate_bundle(directory)
        cfg = GutMIMConfig(**read_json(root / "config.json"))
        processing = read_json(root / "processing.json")
        if processing["max_length"] != cfg.max_len:
            raise ValueError("model and processor sequence limits disagree")
        vocabulary = TaskVocabulary.load(root / "assets/vocabulary.json")
        if tuple(cfg.data_task_class_counts) != tuple(vocabulary.class_counts):
            raise ValueError("model class counts disagree with the frozen task vocabulary")
        model = cls(cfg, pool_manifest=str(root / "assets/pool.json"),
                    taxonomy_asset=str(root / "assets/taxonomy.pt"),
                    data_task_vocabulary=str(root / "assets/vocabulary.json"),
                    cooccurrence_asset=str(root / "assets/cooccurrence.pt"))
        weights = torch.load(root / "model.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
        model.to(torch.device(device))
        model.eval()
        model._bundle_root = root
        return model

    @classmethod
    def from_assets(cls, directory, *, config=None, seed=42, device="cpu"):
        from gutmim.artifacts import read_json, validate_bundle
        from gutmim.configuration import GutMIMConfig
        from gutmim.taxonomy import TaskVocabulary
        root, _manifest = validate_bundle(directory)
        cfg = GutMIMConfig(**read_json(root / "config.json")) if config is None else config
        if not isinstance(cfg, GutMIMConfig):
            raise TypeError("config must be a GutMIMConfig")
        vocabulary = TaskVocabulary.load(root / "assets/vocabulary.json")
        if tuple(cfg.data_task_class_counts) != tuple(vocabulary.class_counts):
            raise ValueError("model class counts must match the fixed task vocabulary")
        if cfg.max_len != read_json(root / "processing.json")["max_length"]:
            raise ValueError("random initialization must retain the bundle sequence limit; shorten inputs with processor max_length")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = cls(cfg, pool_manifest=str(root / "assets/pool.json"),
                        taxonomy_asset=str(root / "assets/taxonomy.pt"),
                        data_task_vocabulary=str(root / "assets/vocabulary.json"),
                        cooccurrence_asset=str(root / "assets/cooccurrence.pt"))
        model._bundle_root = root
        return model.to(device)

    def save_pretrained(self, directory):
        import dataclasses
        import shutil
        from pathlib import Path
        from gutmim.artifacts import REQUIRED_FILES, sha256, validate_bundle, write_json
        if self._bundle_root is None:
            raise ValueError("export an inference bundle before saving a model with frozen assets")
        source, _manifest = validate_bundle(self._bundle_root)
        target = Path(directory).expanduser().resolve()
        if target == source or source in target.parents or target in source.parents:
            raise ValueError("save destination must be separate from the source bundle")
        if target.exists():
            raise FileExistsError("save destination must not already exist")
        target.mkdir(parents=True)
        for name in sorted(REQUIRED_FILES - {"model.pt", "config.json"}):
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, destination)
        write_json(target / "config.json", dataclasses.asdict(self.config))
        torch.save({key: value.detach().cpu().clone() for key, value in self.state_dict().items()}, target / "model.pt")
        write_json(target / "manifest.json", {"schema": "gutmim.inference_bundle",
                   "files": {name: sha256(target / name) for name in sorted(REQUIRED_FILES)}})

    @torch.inference_mode()
    def encode(self, model_inputs, *, pooling=None):
        result = self(model_inputs)
        if pooling is None:
            return {"hidden_states": result["hidden_states"], "input_mask": result["input_mask"]}
        if pooling != "mean":
            raise ValueError("pooling must be None or explicitly 'mean'")
        weights = result["input_mask"].unsqueeze(-1).to(result["hidden_states"].dtype)
        return (result["hidden_states"] * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)

    @torch.inference_mode()
    def reconstruct(self, model_inputs, *, abundance_mask=None, taxonomy_mask=None, top_k=5):
        if self.training:
            raise ValueError("call eval() before reconstruction")
        if abundance_mask is None and taxonomy_mask is None:
            raise ValueError("provide an explicit reconstruction mask")
        inputs = dict(model_inputs)
        real = inputs["input_mask"].bool()
        if top_k < 1:
            raise ValueError("top_k must be positive")
        for mask, names in ((abundance_mask, ("abundance_task_mask",)),
                            (taxonomy_mask, ("taxonomy_task_mask", "cooccurrence_task_mask"))):
            if mask is None:
                continue
            if mask.dtype != torch.bool or mask.shape != real.shape or mask.device != real.device or bool((mask & ~real).any()):
                raise ValueError("reconstruction mask must be boolean, on the input device, and select real tokens only")
            for name in names:
                inputs[name] = mask
        if taxonomy_mask is not None:
            for name in ("data_taxon_ids", "data_residual_ids", "reference_anchor_id",
                         "reference_match_depth", "cooccurrence_id", "co_available", "task_node_id"):
                if name in inputs:
                    inputs[name] = inputs[name].masked_fill(taxonomy_mask, 0)
        reference = None
        if abundance_mask is not None:
            visible = real & ~abundance_mask
            if bool((abundance_mask.any(-1) & ~visible.any(-1)).any()):
                raise ValueError("abundance reconstruction requires a visible token in each masked sample")
            reference = (model_inputs["abund_vals"] * visible).sum(-1) / visible.sum(-1).clamp_min(1)
            centered = model_inputs["abund_vals"] - reference.unsqueeze(-1)
            inputs["abund_vals"] = centered.masked_fill(~visible, 0)
        result = self(inputs)
        output = {"input_mask": real}
        if abundance_mask is not None:
            output["abundance_positions"] = torch.nonzero(abundance_mask, as_tuple=False)
            positions = output["abundance_positions"]
            output["abundance_clr"] = result["abundance_prediction"][abundance_mask] + reference[positions[:, 0]]
        if taxonomy_mask is not None:
            output["taxonomy_positions"] = result["taxonomy_positions"]
            if result["taxonomy_logits"] is None:
                raise ValueError("taxonomy reconstruction mask must select at least one token")
            paths, depths, scores = self.mtm.decode_topk(result["taxonomy_logits"], k=top_k,
                                                        candidate_mask=result["taxonomy_candidate_masks"])
            output.update(taxonomy_paths=paths, taxonomy_depths=depths, taxonomy_log_scores=scores)
        return output
