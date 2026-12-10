"""Reference priors and the independent trusted data-identity contract."""
from __future__ import annotations

import hashlib
import json
import unicodedata
from difflib import SequenceMatcher
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from gutmim.artifacts import relative_file


MODEL_RANKS = ("domain", "phylum", "class", "order", "family", "genus")
REFERENCE_RANK_PREFIXES = ("d", "p", "c", "o", "f", "g")
TAXONOMY_DIMENSION = 6
ROOT_NODE_ID = 0
NO_LOCAL_FEATURE_ID = 0
DATA_IDENTITY_SCHEMA = "guttum.data_identity.silva_reference"
DATA_TASK_VOCABULARY_SCHEMA = "guttum.reference_task_vocabulary"
IDENTITY_CONTRACT = "confirmed-silva-node;unresolved-raw-feature;train-reference-subtree"

USER_DATA_IDENTITY_SCHEMA = "gutmim.data_identity.user_taxonomy"
USER_TASK_VOCABULARY_SCHEMA = "gutmim.user_task_vocabulary"
USER_IDENTITY_CONTRACT = "confirmed-reference-node;unresolved-raw-feature;train-reference-subtree"

MISSING_TAXON_LABELS = frozenset({
    "", "na", "n/a", "none", "null", "nan", "unknown", "unclassified",
    "unidentified", "not available", "not assigned", "not applicable", "-", "__",
})
REFERENCE_PARSER_RULES = {
    "reference_ranks": ["d", "p", "c", "o", "f", "g", "s"],
    "model_ranks": list(MODEL_RANKS),
    "ignore_species": True,
    "normalization": "NFKC;casefold;underscore-and-hyphen-to-space;collapse-whitespace",
    "identity": "raw-reference-labels-with-complete-ancestor-path",
}
REFERENCE_PARSER_FINGERPRINT = hashlib.sha256(json.dumps(REFERENCE_PARSER_RULES, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class TaxonomyResolutionError(ValueError):
    pass


class TaxonomyAmbiguityError(TaxonomyResolutionError):
    pass


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_label(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value).strip()).casefold()
    text = text.replace("_", " ").replace("-", " ")
    return " ".join(text.split())


def _normalise_data_label(value: object) -> str:
    normalized = _normalise_label(value)
    return "" if normalized in MISSING_TAXON_LABELS or not normalized.strip("_") else normalized


def _clean_reference_label(value: object) -> str:
    text = str(value).strip()
    if not text:
        raise TaxonomyResolutionError("reference lineage contains an empty model-level label")
    return text


def _trusted_prefix(values: Sequence[str]) -> tuple[str, ...]:
    result: list[str] = []
    missing = False
    for value in values:
        missing = missing or not value
        result.append("" if missing else value)
    return tuple(result)


def _merge_hmc_parts(text: str) -> list[str]:
    """Parse the fixed HMC dotted field format; this is not fuzzy matching."""
    parts = [part.strip() for part in str(text).split(".") if part.strip()]
    if len(parts) == TAXONOMY_DIMENSION:
        return parts
    exact_pairs = {"P.palmC41", "t0.6.f"}
    explicit_prefix_pairs = {"ADurb": "Bin"}
    merged: list[str] = []
    index = 0
    while index < len(parts):
        current = parts[index]
        if index + 1 < len(parts):
            following = parts[index + 1]
            pair = f"{current}.{following}"
            if pair in exact_pairs or (current in explicit_prefix_pairs and following.startswith(explicit_prefix_pairs[current])) or (current.endswith("ANT") and following.startswith("L")):
                merged.append(pair)
                index += 2
                continue
        if merged and (len(current) == 1 or not current[0].isupper()):
            merged[-1] = f"{merged[-1]}.{current}"
        else:
            merged.append(current)
        index += 1
    return merged


def parse_reference_line(line: str) -> tuple[str, ...]:
    fields: dict[str, str] = {}
    for item in str(line).strip().split(";"):
        item = item.strip()
        if not item:
            continue
        prefix, separator, value = item.partition("__")
        if not separator or prefix not in (*REFERENCE_RANK_PREFIXES, "s"):
            raise TaxonomyResolutionError(f"reference lineage has an invalid rank field: {item!r}")
        if prefix in fields and fields[prefix] != value.strip():
            raise TaxonomyAmbiguityError(f"reference lineage repeats rank {prefix!r} with conflicting labels")
        fields[prefix] = value.strip()
    if any(prefix not in fields for prefix in REFERENCE_RANK_PREFIXES):
        raise TaxonomyResolutionError("reference lineage lacks a complete domain-to-genus path")
    return tuple(_clean_reference_label(fields[prefix]) for prefix in REFERENCE_RANK_PREFIXES)


def parse_corpus_taxonomy(text: str, source: str = "SILVA") -> tuple[str, ...]:
    source_name = str(source).upper()
    if source_name == "HMC":
        trusted_text = str(text).split("..", 1)[0] if ".." in str(text) else str(text)
        parts = _merge_hmc_parts(trusted_text)
        if len(parts) > TAXONOMY_DIMENSION:
            raise TaxonomyResolutionError(f"HMC taxonomy path has more than six ranks: {text!r}")
        return _trusted_prefix([_normalise_data_label(value) for value in parts + [""] * (TAXONOMY_DIMENSION - len(parts))])
    if source_name != "SILVA":
        raise TaxonomyResolutionError("taxonomy source must be SILVA or HMC")
    prefixes = {prefix: index for index, prefix in enumerate(REFERENCE_RANK_PREFIXES)}
    values = [""] * TAXONOMY_DIMENSION
    seen: dict[str, str] = {}
    parsed = False
    for item in str(text).split(";"):
        item = item.strip()
        if not item:
            continue
        prefix, separator, value = item.partition("__")
        if item == "__":
            continue
        if not separator:
            raise TaxonomyResolutionError(f"SILVA taxonomy has an invalid rank field: {item!r}")
        prefix = prefix.strip().casefold()
        if prefix == "k":
            prefix = "d"
        if prefix == "s":
            continue
        if prefix not in prefixes:
            raise TaxonomyResolutionError(f"SILVA taxonomy has an unsupported rank field: {prefix!r}")
        cleaned = _normalise_data_label(value)
        if prefix in seen and seen[prefix] != cleaned:
            raise TaxonomyAmbiguityError(f"SILVA taxonomy contains conflicting labels for rank {prefix!r}")
        seen[prefix] = cleaned
        values[prefixes[prefix]] = cleaned
        parsed = True
    if not parsed:
        return tuple(values)
    return _trusted_prefix(values)


@dataclass(frozen=True)
class TaxonomyResolution:
    reference_anchor_id: int
    reference_level_ids: tuple[int, ...]
    reference_level_mask: tuple[bool, ...]
    reference_match_depth: int
    data_trusted_depth: int
    parse_status: str
    match_status: str
    source: str
    original: str
    data_path: tuple[str, ...]
    data_taxon_key: str
    matched_path: tuple[str, ...]
    audit: Mapping[str, Any]

    @property
    def confirmed(self) -> bool:
        return self.match_status == "confirmed"

    def __post_init__(self) -> None:
        if len(self.reference_level_ids) != TAXONOMY_DIMENSION or len(self.reference_level_mask) != TAXONOMY_DIMENSION:
            raise ValueError("taxonomy resolution must contain six reference IDs and six validity flags")
        if not 0 <= self.reference_match_depth <= TAXONOMY_DIMENSION or not 0 <= self.data_trusted_depth <= TAXONOMY_DIMENSION:
            raise ValueError("taxonomy depths must be between zero and six")
        if any(bool(self.reference_level_mask[index]) != (index < self.reference_match_depth) for index in range(TAXONOMY_DIMENSION)):
            raise ValueError("reference_level_mask must represent a contiguous matched prefix")
        if len(self.data_path) != TAXONOMY_DIMENSION:
            raise ValueError("data_path must contain six trusted-path slots")
        if self.data_trusted_depth and not self.data_taxon_key:
            raise ValueError("a parsed trusted path must have a data identity key")
        if any(value < 0 for value, valid in zip(self.reference_level_ids, self.reference_level_mask) if valid) or any(value != -1 for value, valid in zip(self.reference_level_ids, self.reference_level_mask) if not valid):
            raise ValueError("reference IDs must be -1 exactly at invalid levels")


@dataclass(frozen=True)
class TaxonomyPool:
    manifest_path: Path
    manifest: Mapping[str, Any]
    nodes: tuple[Mapping[str, Any], ...]
    anchor_index: Mapping[tuple[str, ...], int]
    numeric_index: Mapping[tuple[int, ...], int]
    feature_to_local_id: Mapping[str, int]
    class_counts: tuple[int, ...]
    pool_fingerprint: str
    reference_sha256: str
    parser_fingerprint: str

    @property
    def identity_namespace(self) -> str:
        return str(self.manifest.get("identity_namespace", "silva"))

    @property
    def identity_contract(self) -> str:
        return USER_IDENTITY_CONTRACT if self.identity_namespace == "reference" else IDENTITY_CONTRACT

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def local_feature_count(self) -> int:
        return max(self.feature_to_local_id.values(), default=0) + 1

    @property
    def encoder_path(self) -> Path:
        record = self.manifest.get("assets", {}).get("encoder")
        if not isinstance(record, Mapping) or not record.get("path"):
            raise TaxonomyResolutionError("taxonomy pool manifest does not define the frozen encoder asset")
        return relative_file(self.manifest_path.parent, str(record["path"]))

    def path_node_ids(self, node_id: int) -> tuple[int, ...]:
        if not 0 <= int(node_id) < self.node_count:
            raise TaxonomyResolutionError(f"reference node ID is outside the pool: {node_id}")
        values = tuple(int(value) for value in self.nodes[int(node_id)].get("path_node_ids", ()))
        return values + (-1,) * (TAXONOMY_DIMENSION - len(values))

    @classmethod
    def load(cls, manifest_path: str | Path) -> "TaxonomyPool":
        path = Path(manifest_path).expanduser().resolve()
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("schema") != "gutmim.taxonomy_pool" or tuple(manifest.get("ranks", ())) != MODEL_RANKS:
            raise TaxonomyResolutionError("taxonomy pool is not the canonical reference-tree schema")
        if manifest.get("special_tokens") != {"PAD": 0, "NORMAL": 1}:
            raise TaxonomyResolutionError("taxonomy pool must use PAD=0 and NORMAL=1 only")
        if manifest.get("identity_namespace", "silva") not in {"silva", "reference"}:
            raise TaxonomyResolutionError("unsupported reference identity namespace")
        reference = manifest.get("reference", {})
        if reference.get("parser_fingerprint") != REFERENCE_PARSER_FINGERPRINT:
            raise TaxonomyResolutionError("reference parser rules do not match the pool manifest")
        if not reference.get("sha256"):
            raise TaxonomyResolutionError("reference content fingerprint is required")
        node_record = manifest.get("assets", {}).get("nodes")
        if not isinstance(node_record, Mapping) or not node_record.get("path"):
            raise TaxonomyResolutionError("taxonomy pool manifest lacks nodes asset")
        node_path = relative_file(path.parent, str(node_record["path"]))
        if sha256_file(node_path) != str(node_record.get("sha256", "")):
            raise TaxonomyResolutionError(f"taxonomy pool nodes sha256 mismatch: {node_path}")
        payload = json.loads(node_path.read_text(encoding="utf-8"))
        nodes = tuple(payload.get("nodes", ()))
        if not nodes or int(nodes[0].get("reference_node_id", -1)) != ROOT_NODE_ID:
            raise TaxonomyResolutionError("taxonomy pool must start with reference root node zero")
        anchors: dict[tuple[str, ...], int] = {}
        numeric: dict[tuple[int, ...], int] = {}
        for expected, node in enumerate(nodes):
            if int(node.get("reference_node_id", -1)) != expected:
                raise TaxonomyResolutionError("reference node IDs must be contiguous")
            depth = int(node.get("depth", -1))
            raw_labels = tuple(str(value) for value in node.get("labels", ()))
            normalized = tuple(str(value) for value in node.get("normalized_labels", ()))
            ids = tuple(int(value) for value in node.get("reference_level_ids", ()))
            if len(ids) != TAXONOMY_DIMENSION or len(raw_labels) != depth or len(normalized) != depth or not 0 <= depth <= TAXONOMY_DIMENSION:
                raise TaxonomyResolutionError("reference node record has an invalid depth or label path")
            if normalized in anchors:
                raise TaxonomyResolutionError(f"duplicate normalized reference path: {normalized}")
            anchors[normalized] = expected
            if depth:
                numeric_key = ids[:depth]
                if numeric_key in numeric:
                    raise TaxonomyResolutionError(f"reference numeric prefix maps to multiple nodes: {numeric_key}")
                numeric[numeric_key] = expected
        fingerprint = str(manifest.get("pool_fingerprint", ""))
        if payload.get("pool_fingerprint") != fingerprint or len(tuple(manifest.get("class_counts", ()))) != TAXONOMY_DIMENSION:
            raise TaxonomyResolutionError("taxonomy pool fingerprint or class counts are invalid")
        return cls(path, manifest, nodes, anchors, numeric, {}, tuple(int(value) for value in manifest["class_counts"]), fingerprint, str(reference.get("sha256", "")), str(reference["parser_fingerprint"]))


class TaxonomyResolver:
    def __init__(self, pool: TaxonomyPool, aliases: Mapping[str, Any] | None = None):
        payload = dict(aliases or {})
        self.pool = pool
        default_phyla = {
            "bacillota": "firmicutes",
            "pseudomonadota": "proteobacteria",
            "actinomycetota": "actinobacteriota",
            "cyanobacteriota": "cyanobacteria",
            "chloroflexota": "chloroflexi",
            "thermodesulfobacteriota": "desulfobacterota",
            "thermoproteota": "crenarchaeota",
            "halobacteriota": "halobacterota",
        }
        supplied = payload.get("label_replacements", {})
        supplied_evidence = {_normalise_label(key): str(value).strip() for key, value in payload.get("label_replacement_evidence", {}).items()}
        if any(not supplied_evidence.get(_normalise_label(key)) for key in supplied):
            raise TaxonomyResolutionError("every explicit label synonym requires evidence")
        self.default_phylum_aliases = default_phyla if pool.identity_namespace == "silva" else {}
        self.explicit_aliases = {_normalise_label(key): _normalise_label(value) for key, value in supplied.items()}
        self.alias_evidence = {
            "bacillota": "NCBI Taxonomy taxon 1239; full SILVA path required",
            "pseudomonadota": "NCBI Taxonomy taxon 1224; full SILVA path required",
            "actinomycetota": "NCBI Taxonomy taxon 201174; full SILVA path required",
            "cyanobacteriota": "NCBI Taxonomy taxon 1117; full SILVA path required",
            "chloroflexota": "NCBI Taxonomy taxon 200795; full SILVA path required",
            "thermodesulfobacteriota": "NCBI Taxonomy taxon 200940; full SILVA path required",
            "thermoproteota": "NCBI Taxonomy taxon 28889; full SILVA path required",
            "halobacteriota": "SeqCode Registry Halobacteriota orthographic variant Halobacterota; full SILVA path required",
        }
        self.alias_evidence.update(supplied_evidence)
        self.path_mappings = tuple(payload.get("path_mappings", ())) if isinstance(payload.get("path_mappings", ()), list) else ()
        self._text_cache: dict[tuple[str, str, str], TaxonomyResolution] = {}
        self._near_path_indexes: dict[tuple[int, int], dict[tuple[str, ...], list[int]]] = {}

    @staticmethod
    def _one_edit_apart(left: str, right: str) -> bool:
        if abs(len(left) - len(right)) > 1:
            return False
        if len(left) == len(right):
            return sum(a != b for a, b in zip(left, right)) == 1
        short, long = sorted((left, right), key=len)
        for offset in range(len(long)):
            if short == long[:offset] + long[offset + 1:]:
                return True
        return False

    @staticmethod
    def _informative_terminal(label: str) -> bool:
        return bool(label) and label not in {"incertae sedis", "uncultured", "unclassified", "unknown"} and not label.startswith(("uncultured ", "unclassified ", "unknown "))

    def _near_path_candidates(self, path: tuple[str, ...], depth: int) -> list[dict[str, Any]]:
        if depth < 5 or not self._informative_terminal(path[depth - 1]):
            return []
        candidates: list[dict[str, Any]] = []
        for rank in range(1, depth):
            index_key = (depth, rank)
            index = self._near_path_indexes.get(index_key)
            if index is None:
                index = {}
                for node in self.pool.nodes:
                    if int(node["depth"]) != depth:
                        continue
                    labels = tuple(str(value) for value in node["normalized_labels"])
                    index.setdefault(labels[:rank] + labels[rank + 1:], []).append(int(node["reference_node_id"]))
                self._near_path_indexes[index_key] = index
            key = path[:rank] + path[rank + 1:depth]
            for node_id in index.get(key, ()):
                candidate_label = str(self.pool.nodes[node_id]["normalized_labels"][rank])
                provided_label = path[rank]
                if candidate_label == provided_label or not self._informative_terminal(candidate_label) and rank == depth - 1:
                    continue
                similarity = SequenceMatcher(None, provided_label, candidate_label, autojunk=False).ratio()
                if rank == depth - 1:
                    accepted = depth == TAXONOMY_DIMENSION and min(len(provided_label), len(candidate_label)) >= 5 and self._one_edit_apart(provided_label, candidate_label)
                    rule = "unique_one_edit_terminal_under_exact_parent"
                elif depth == TAXONOMY_DIMENSION:
                    accepted = True
                    rule = "unique_interior_difference_with_five_exact_ranks_and_same_informative_genus"
                else:
                    accepted = similarity >= 0.80
                    rule = "unique_interior_difference_with_four_exact_ranks_and_similar_label"
                candidates.append({
                    "reference_node_id": node_id, "rank": MODEL_RANKS[rank],
                    "provided_label": provided_label, "reference_label": candidate_label,
                    "similarity": round(similarity, 4), "rule": rule, "eligible": accepted,
                })
        return candidates

    def _failed(self, *, parse_status: str, source: str, original: str, feature_key: str | None, reason: str, data_path: tuple[str, ...] = ()) -> TaxonomyResolution:
        depth = sum(bool(value) for value in data_path)
        padded_path = tuple(data_path) + ("",) * (TAXONOMY_DIMENSION - len(data_path))
        raw_identity = f"raw:{hashlib.sha256(str(feature_key or (source + ':' + original)).encode()).hexdigest()}"
        return TaxonomyResolution(ROOT_NODE_ID, (-1,) * TAXONOMY_DIMENSION, (False,) * TAXONOMY_DIMENSION, 0, depth, parse_status, "not_attempted", source, original, padded_path, raw_identity, (), {
            "feature_key": feature_key, "reason": reason, "provided_path": list(data_path), "reference_path": [], "reference_anchor_id": ROOT_NODE_ID, "alias_applied": False, "mapping_basis": "parse_failure",
        })

    def _reference_labels(self, source: str, data_path: tuple[str, ...]) -> tuple[tuple[str, ...], list[str]]:
        values = list(data_path[:sum(bool(value) for value in data_path)])
        evidence: list[str] = []
        replaced: list[str] = []
        for rank, value in enumerate(values):
            replacement = self.explicit_aliases.get(value, self.default_phylum_aliases.get(value, value) if rank == 1 else value)
            if replacement != value:
                evidence.append(f"label:{value}->{replacement}:{self.alias_evidence.get(value, 'explicit')}")
            replaced.append(replacement)
        for mapping in self.path_mappings:
            if not isinstance(mapping, Mapping):
                continue
            if str(mapping.get("source", source)).upper() != source:
                continue
            from_path = tuple(_normalise_label(value) for value in mapping.get("from", ()))
            to_path = tuple(_normalise_label(value) for value in mapping.get("to", ()))
            basis = str(mapping.get("evidence", "")).strip()
            if not from_path or len(from_path) != len(to_path) or not basis or any(not value for value in (*from_path, *to_path)):
                raise TaxonomyResolutionError("every path mapping needs non-empty equal-length paths and evidence")
            if tuple(replaced[: len(from_path)]) == from_path:
                replaced = list(to_path) + replaced[len(from_path):]
                evidence.append(f"path:{'/'.join(from_path)}=>{'/'.join(to_path)}:{basis}")
                break
        return _trusted_prefix(replaced + [""] * (TAXONOMY_DIMENSION - len(replaced))), evidence

    def resolve_text(self, text: str, *, source: str = "SILVA", feature_key: str | None = None) -> TaxonomyResolution:
        source_name, original = str(source).upper(), str(text)
        key = (source_name, original, str(feature_key or ""))
        if key in self._text_cache:
            return self._text_cache[key]
        try:
            data_path = parse_corpus_taxonomy(original, source_name)
        except TaxonomyAmbiguityError as exc:
            result = self._failed(parse_status="ambiguous", source=source_name, original=original, feature_key=feature_key, reason=str(exc))
            self._text_cache[key] = result
            return result
        except TaxonomyResolutionError as exc:
            result = self._failed(parse_status="invalid", source=source_name, original=original, feature_key=feature_key, reason=str(exc))
            self._text_cache[key] = result
            return result
        data_depth = sum(bool(value) for value in data_path)
        if data_depth == 0:
            result = self._failed(
                parse_status="missing",
                source=source_name,
                original=original,
                feature_key=feature_key,
                reason="taxonomy contains no trusted non-placeholder label",
            )
            self._text_cache[key] = result
            return result
        raw_identity = f"raw:{hashlib.sha256(str(feature_key or (source_name + ':' + original)).encode()).hexdigest()}"
        reference_path, evidence = self._reference_labels(source_name, data_path)
        reference_depth = sum(bool(value) for value in reference_path)
        confirmed_node = self.pool.anchor_index.get(tuple(reference_path[:reference_depth]))
        near_candidates = [] if confirmed_node is not None or self.pool.identity_namespace != "silva" else self._near_path_candidates(reference_path, reference_depth)
        eligible = [candidate for candidate in near_candidates if candidate["eligible"]]
        accepted = eligible[0] if len(eligible) == 1 else None
        candidate_audit = {
            "near_path_candidates": near_candidates[:5],
            "near_path_candidate_count": len(near_candidates),
            "eligible_candidate_count": len(eligible),
        } if near_candidates else {}
        if accepted is not None and reference_depth == data_depth:
            matched_node = int(accepted["reference_node_id"])
            node = self.pool.nodes[matched_node]
            result = TaxonomyResolution(
                matched_node, tuple(int(value) for value in node["reference_level_ids"]),
                tuple(index < data_depth for index in range(TAXONOMY_DIMENSION)),
                data_depth, data_depth, "parsed", "confirmed", source_name, original,
                data_path, f"{self.pool.identity_namespace}:{matched_node}", tuple(str(value) for value in node["labels"]),
                {
                    "feature_key": feature_key, "provided_path": list(data_path),
                    "reference_query_path": list(reference_path), "reference_path": list(node["labels"]),
                    "reference_anchor_id": matched_node, "provided_depth": data_depth,
                    "reference_match_depth": data_depth, "alias_applied": bool(evidence),
                    "mapping_basis": evidence + [accepted],
                    "annotation_status": "incomplete" if data_depth < TAXONOMY_DIMENSION else "complete",
                    **candidate_audit,
                },
            )
            self._text_cache[key] = result
            return result
        matched_depth = 0
        matched_node = ROOT_NODE_ID
        for depth in range(reference_depth, 0, -1):
            node_id = self.pool.anchor_index.get(tuple(reference_path[:depth]))
            if node_id is not None:
                matched_depth, matched_node = depth, int(node_id)
                break
        annotation_status = "incomplete" if data_depth < TAXONOMY_DIMENSION else "complete"
        if not matched_depth:
            result = TaxonomyResolution(ROOT_NODE_ID, (-1,) * TAXONOMY_DIMENSION, (False,) * TAXONOMY_DIMENSION, 0, data_depth, "parsed", "unmatched", source_name, original, data_path, raw_identity, (), {
                "feature_key": feature_key, "provided_path": list(data_path), "reference_query_path": list(reference_path), "reference_path": [], "reference_anchor_id": ROOT_NODE_ID, "provided_depth": data_depth, "reference_match_depth": 0, "alias_applied": bool(evidence), "mapping_basis": evidence or ["normalization_only"], "annotation_status": annotation_status, **candidate_audit,
            })
        else:
            node = self.pool.nodes[matched_node]
            confirmed = matched_depth == data_depth == reference_depth
            result = TaxonomyResolution(matched_node, tuple(int(value) for value in node["reference_level_ids"]), tuple(index < matched_depth for index in range(TAXONOMY_DIMENSION)), matched_depth, data_depth, "parsed", "confirmed" if confirmed else "ancestor", source_name, original, data_path, f"{self.pool.identity_namespace}:{matched_node}" if confirmed else raw_identity, tuple(str(value) for value in node["labels"]), {
                "feature_key": feature_key, "provided_path": list(data_path), "reference_query_path": list(reference_path), "reference_path": list(node["labels"]), "reference_anchor_id": matched_node, "provided_depth": data_depth, "reference_match_depth": matched_depth, "alias_applied": bool(evidence), "mapping_basis": evidence or ["normalization_only"], "annotation_status": annotation_status, **candidate_audit,
            })
        self._text_cache[key] = result
        return result


@dataclass(frozen=True)
class TaskVocabulary:
    manifest_path: Path
    manifest: Mapping[str, Any]
    level_data_nodes: tuple[tuple[int, ...], ...]
    task_node_keys: tuple[str, ...]
    task_parent_node: tuple[int, ...]
    task_depths: tuple[int, ...]
    task_to_data_taxon_id: tuple[int, ...]
    data_taxon_id_by_key: Mapping[str, int]
    residual_id_by_key: Mapping[str, int]
    data_key_by_id: Mapping[int, str]
    data_path_by_key: Mapping[str, tuple[str, ...]]
    trusted_depth_by_key: Mapping[str, int]
    class_counts: tuple[int, ...]
    task_fingerprint: str
    data_identity_fingerprint: str

    @classmethod
    def load(cls, manifest_path: str | Path) -> "TaskVocabulary":
        path = Path(manifest_path).expanduser().resolve()
        manifest = json.loads(path.read_text(encoding="utf-8"))
        namespace = manifest.get("identity_namespace", "silva")
        definitions = {"silva": (DATA_TASK_VOCABULARY_SCHEMA, DATA_IDENTITY_SCHEMA, IDENTITY_CONTRACT),
                       "reference": (USER_TASK_VOCABULARY_SCHEMA, USER_DATA_IDENTITY_SCHEMA, USER_IDENTITY_CONTRACT)}
        if namespace not in definitions:
            raise TaxonomyResolutionError("unsupported task identity namespace")
        task_schema, identity_schema, identity_contract = definitions[namespace]
        if manifest.get("schema") != task_schema or manifest.get("identity_schema") != identity_schema:
            raise TaxonomyResolutionError("task vocabulary identity schema does not match its namespace")
        if manifest.get("identity_contract") != identity_contract:
            raise TaxonomyResolutionError("task vocabulary identity contract does not match the reference resolver")
        levels = manifest.get("levels", [])
        if len(levels) != TAXONOMY_DIMENSION:
            raise TaxonomyResolutionError("task vocabulary must contain six model levels")
        level_nodes = tuple(tuple(int(value) for value in level.get("task_node_ids", ())) for level in levels)
        counts = tuple(int(level.get("class_count", -1)) for level in levels)
        if counts != tuple(len(values) for values in level_nodes) or any(count <= 0 for count in counts):
            raise TaxonomyResolutionError("task vocabulary contains an empty or inconsistent level")
        task_keys = tuple(str(value) for value in manifest.get("task_node_keys", ()))
        parents = tuple(int(value) for value in manifest.get("task_parent_node_ids", ()))
        depths = tuple(int(value) for value in manifest.get("task_node_depths", ()))
        terminal = tuple(int(value) for value in manifest.get("task_to_data_taxon_ids", ()))
        reference_ids = tuple(int(value) for value in manifest.get("task_to_reference_node_ids", ()))
        n = len(task_keys)
        if not n or task_keys[0] != "ROOT" or any(len(values) != n for values in (parents, depths, terminal, reference_ids)):
            raise TaxonomyResolutionError("invalid reference task-node registry")
        if parents[0] != ROOT_NODE_ID or depths[0] != 0 or reference_ids[0] != ROOT_NODE_ID or terminal[0] != 0:
            raise TaxonomyResolutionError("invalid task root")
        if len(set(task_keys)) != n or len(set(reference_ids)) != n:
            raise TaxonomyResolutionError("duplicate task or reference nodes")
        for node in range(1, n):
            if not 0 <= parents[node] < node or not 1 <= depths[node] <= TAXONOMY_DIMENSION or depths[parents[node]] + 1 != depths[node]:
                raise TaxonomyResolutionError("task parent/depth mismatch")
            if reference_ids[node] <= 0 or task_keys[node] != f"{namespace}:{reference_ids[node]}":
                raise TaxonomyResolutionError("task key/reference node mismatch")
        for depth, nodes in enumerate(level_nodes, 1):
            if len(set(nodes)) != len(nodes) or set(nodes) != {node for node in range(1, n) if depths[node] == depth}:
                raise TaxonomyResolutionError("task level registry mismatch")
            if tuple(levels[depth - 1].get("reference_node_ids", ())) != tuple(reference_ids[node] for node in nodes):
                raise TaxonomyResolutionError("task level reference mapping mismatch")
        registry = manifest.get("data_identity_registry", [])
        if not isinstance(registry, list) or not registry:
            raise TaxonomyResolutionError("data identity registry is required")
        data_by_key = {}
        data_path_by_key = {}
        trusted_depth_by_key = {}
        for row in registry:
            key = str(row["data_taxon_key"])
            reference = int(row["confirmed_reference_node_id"])
            labels = tuple(str(value) for value in row.get("reference_path", ()))
            if key in data_by_key or (reference > 0 and key != f"{namespace}:{reference}") or (reference == 0 and not key.startswith("raw:")) or reference < 0:
                raise TaxonomyResolutionError("invalid or duplicate SILVA/raw identity")
            if (reference > 0 and not 1 <= len(labels) <= TAXONOMY_DIMENSION) or (reference == 0 and labels):
                raise TaxonomyResolutionError("confirmed reference path mismatch")
            data_by_key[key] = int(row["data_taxon_id"])
            data_path_by_key[key] = labels
            trusted_depth_by_key[key] = len(labels)
        if len(set(data_by_key.values())) != len(data_by_key) or any(value <= 0 for value in data_by_key.values()):
            raise TaxonomyResolutionError("data IDs must be unique and positive")
        data_key_by_id = {value: key for key, value in data_by_key.items()}
        residual_by_key = {str(key): int(value) for key, value in manifest.get("residual_id_by_data_taxon_key", {}).items()}
        if set(residual_by_key) != set(data_by_key) or any(value <= 0 for value in residual_by_key.values()) or len(set(residual_by_key.values())) != len(residual_by_key):
            raise TaxonomyResolutionError("invalid frozen residual registry")
        task_by_key = {str(key): int(value) for key, value in manifest.get("task_node_by_data_taxon_key", {}).items()}
        confirmed_keys = {key for key in data_by_key if key.startswith(namespace + ":")}
        if set(task_by_key) != confirmed_keys or set(manifest.get("level_ids_by_data_taxon_key", {})) != confirmed_keys:
            raise TaxonomyResolutionError("confirmed identity/task mapping mismatch")
        for key, node in task_by_key.items():
            if not 0 < node < n or task_keys[node] != key or depths[node] != trusted_depth_by_key[key] or terminal[node] != data_by_key[key]:
                raise TaxonomyResolutionError("identity terminal/depth mapping mismatch")
            lineage = []
            cursor = node
            while cursor:
                lineage.append(cursor)
                cursor = parents[cursor]
            expected = tuple(reversed(lineage)) + (-1,) * (TAXONOMY_DIMENSION - len(lineage))
            if tuple(manifest["level_ids_by_data_taxon_key"][key]) != expected:
                raise TaxonomyResolutionError("identity level IDs disagree with task ancestry")
        if any(value and (value not in data_key_by_id or task_by_key.get(data_key_by_id[value]) != node) for node, value in enumerate(terminal)):
            raise TaxonomyResolutionError("task terminal references an invalid identity")
        identity_definition = [{"data_taxon_id": row["data_taxon_id"], "data_taxon_key": row["data_taxon_key"],
                                "confirmed_reference_node_id": row["confirmed_reference_node_id"]} for row in registry]
        identity_hash = hashlib.sha256(json.dumps({"registry": identity_definition, "identity_schema": identity_schema}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        task_definition = {key: value for key, value in manifest.items() if key not in {"data_identity_registry", "task_fingerprint"}}
        task_hash = hashlib.sha256(json.dumps(task_definition, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if identity_hash != manifest.get("data_identity_fingerprint") or task_hash != manifest.get("task_fingerprint"):
            raise TaxonomyResolutionError("task vocabulary content fingerprint mismatch")
        return cls(path, manifest, level_nodes, task_keys, parents, depths, terminal, data_by_key, residual_by_key,
                   data_key_by_id, data_path_by_key, trusted_depth_by_key, counts, task_hash, identity_hash)


    @property
    def node_count(self) -> int:
        return len(self.task_node_keys)

    @property
    def residual_vocab_size(self) -> int:
        return max(self.residual_id_by_key.values(), default=0)

    def task_node_id(self, data_taxon_key: str) -> int:
        return int(self.manifest.get("task_node_by_data_taxon_key", {}).get(str(data_taxon_key), ROOT_NODE_ID))

    def taxonomy_path(self, data_taxon_key: str) -> tuple[str, ...]:
        key = str(data_taxon_key)
        path = self.data_path_by_key.get(key)
        depth = self.trusted_depth_by_key.get(key, 0)
        if path is None or depth < 1:
            raise TaxonomyResolutionError(f"data identity has no trusted taxonomy prefix: {key}")
        return path[:depth]

    def data_identity_for_task_node(self, task_node_id: int) -> str:
        node = int(task_node_id)
        if node <= 0 or node >= len(self.task_to_data_taxon_id):
            raise TaxonomyResolutionError(f"invalid terminal task node: {node}")
        data_id = int(self.task_to_data_taxon_id[node])
        key = self.data_key_by_id.get(data_id)
        if not data_id or key is None:
            raise TaxonomyResolutionError(f"task node does not identify an output data identity: {node}")
        return key

    def residual_id(self, data_taxon_key: str) -> int:
        return int(self.residual_id_by_key.get(str(data_taxon_key), 0))

    def level_ids(self, data_taxon_key: str) -> tuple[int, ...]:
        values = self.manifest.get("level_ids_by_data_taxon_key", {}).get(str(data_taxon_key))
        if values is None:
            return (-1,) * TAXONOMY_DIMENSION
        return tuple(int(value) for value in values)

    def task_path(self, task_node_id: int) -> tuple[int, ...]:
        node = int(task_node_id)
        if not 0 <= node < self.node_count:
            raise TaxonomyResolutionError(f"invalid task node: {node}")
        path: list[int] = []
        while node != ROOT_NODE_ID:
            path.append(node)
            node = self.task_parent_node[node]
        return tuple(reversed(path))
