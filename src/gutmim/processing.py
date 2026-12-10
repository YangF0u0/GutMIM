"""Frozen taxonomy resolution and deterministic abundance processing."""
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import numpy as np
import torch
from gutmim.artifacts import read_json, validate_bundle
from gutmim.contracts import validate_model_inputs
from gutmim.taxonomy import TaskVocabulary, TaxonomyPool, TaxonomyResolver

@dataclass
class GutMIMBatch:
    model_inputs: dict
    sample_ids: tuple
    token_keys: tuple
    audit: tuple

    def to(self, device):
        return GutMIMBatch({key: value.to(device) for key, value in self.model_inputs.items()},
                           self.sample_ids, self.token_keys, self.audit)

class GutMIMProcessor:
    def __init__(self, pool, vocabulary, cooccurrence, processing):
        self.pool, self.vocabulary = pool, vocabulary
        self.resolver = TaxonomyResolver(pool, processing["aliases"])
        self.processing = processing
        self.key_to_id = {str(key): i + 1 for i, key in enumerate(cooccurrence["data_taxon_keys"])}
        self.available = cooccurrence["available"].bool().cpu()
        if self.available.shape != (len(self.key_to_id) + 1,) or bool(self.available[0]):
            raise ValueError("co-occurrence availability does not match its vocabulary")

    @classmethod
    def from_pretrained(cls, directory, *, max_length=None):
        root, manifest = validate_bundle(directory)
        processing = read_json(root / "processing.json")
        if max_length is not None:
            if isinstance(max_length, bool) or not isinstance(max_length, int) or not 1 <= max_length <= processing["max_length"]:
                raise ValueError("max_length must be positive and within the bundle sequence limit")
            processing["max_length"] = max_length
        result = cls(TaxonomyPool.load(root / "assets/pool.json"),
                     TaskVocabulary.load(root / "assets/vocabulary.json"),
                     torch.load(root / "assets/cooccurrence.pt", map_location="cpu", weights_only=True), processing)
        result.asset_fingerprints = {"taxonomy_pool": result.pool.pool_fingerprint,
            "taxonomy_encoder": manifest["files"]["assets/taxonomy.pt"],
            "data_task_vocabulary": result.vocabulary.task_fingerprint,
            "cooccurrence_asset": manifest["files"]["assets/cooccurrence.pt"]}
        return result

    def __call__(self, *, abundance, taxonomy):
        if not isinstance(abundance, Mapping) or not abundance or not isinstance(taxonomy, Mapping):
            raise ValueError("abundance must map sample IDs to feature-abundance mappings; taxonomy must map feature IDs to lineage strings")
        sample_ids, all_rows, all_audit = [], [], []
        for sample_id, values in abundance.items():
            if not isinstance(sample_id, str) or not sample_id or not isinstance(values, Mapping):
                raise ValueError("sample IDs must be nonempty strings and samples must be mappings")
            grouped = {}
            audit = []
            for feature, raw in values.items():
                if not isinstance(feature, str) or not feature or isinstance(raw, bool):
                    raise ValueError("feature IDs must be nonempty strings and abundance must be numeric")
                value = float(raw)
                if not math.isfinite(value) or value < 0:
                    raise ValueError("abundance must be finite and nonnegative")
                if not value:
                    continue
                lineage = taxonomy.get(feature)
                if not isinstance(lineage, str):
                    raise ValueError("every positive feature needs a taxonomy lineage string")
                resolved = self.resolver.resolve_text(lineage, source=self.processing["taxonomy_source"], feature_key=feature)
                if resolved.parse_status != "parsed" or not resolved.data_trusted_depth:
                    raise ValueError("taxonomy cannot be resolved for feature: " + feature)
                key = resolved.data_taxon_key
                if key in grouped and grouped[key][1].data_trusted_depth != resolved.data_trusted_depth:
                    raise ValueError("canonical identity has conflicting trusted taxonomy depths")
                prior = grouped.get(key, (0.0, resolved))[0]
                total = prior + value
                if not math.isfinite(total):
                    raise ValueError("summed abundance is not finite")
                grouped[key] = (total, resolved)
                audit.append({"feature_id": feature, "token_key": key, "match_status": resolved.match_status,
                              "reference_match_depth": resolved.reference_match_depth})
            if not grouped:
                raise ValueError("every sample must have at least one positive feature")
            selected = sorted(grouped, key=lambda key: (-grouped[key][0], key))[:self.processing["max_length"]]
            selected.sort()
            raw = np.array([grouped[key][0] for key in selected], dtype=np.float64)
            scaled = raw / raw.max()
            logs = np.log(np.maximum(scaled / scaled.sum(), self.processing["clr_epsilon"]))
            clr = (logs - logs.mean()).astype(np.float32)
            rows = []
            for key, value in zip(selected, clr):
                resolved = grouped[key][1]
                co_id = self.key_to_id.get(key, 0)
                rows.append({"token_ids": 1, "data_taxon_ids": self.vocabulary.data_taxon_id_by_key.get(key, 0),
                             "data_residual_ids": self.vocabulary.residual_id(key),
                             "reference_anchor_id": resolved.reference_anchor_id,
                             "reference_match_depth": resolved.reference_match_depth,
                             "cooccurrence_id": co_id, "co_available": bool(self.available[co_id]),
                             "abund_vals": float(value)})
            sample_ids.append(sample_id)
            all_rows.append((selected, rows))
            all_audit.append(tuple(audit))
        length = max(len(rows) for _keys, rows in all_rows)
        types = {"token_ids": torch.long, "data_taxon_ids": torch.long, "data_residual_ids": torch.long,
                 "reference_anchor_id": torch.long, "reference_match_depth": torch.long,
                 "cooccurrence_id": torch.long, "co_available": torch.bool, "abund_vals": torch.float32}
        inputs = {name: torch.tensor([[row[name] for row in rows] + [0] * (length - len(rows))
                                     for _keys, rows in all_rows], dtype=dtype) for name, dtype in types.items()}
        inputs["input_mask"] = inputs["token_ids"].ne(0)
        validate_model_inputs(inputs)
        return GutMIMBatch(inputs, tuple(sample_ids), tuple(tuple(keys) for keys, _rows in all_rows), tuple(all_audit))
