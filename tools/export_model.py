"""Export explicitly supplied training assets into a portable inference bundle.

Run on a compute node. Training checkpoint deserialization requires a trusted source.
"""
import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import torch
from gutmim.artifacts import REQUIRED_FILES, sha256, write_json, validate_bundle
from gutmim.configuration import GutMIMConfig
from gutmim.taxonomy import TaxonomyPool, TaskVocabulary, IDENTITY_CONTRACT

def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items() if key not in {
            "path", "source_path", "source_checkpoint", "created_at", "timestamp", "date", "version"}}
    if isinstance(value, list):
        return [clean(item) for item in value]
    if isinstance(value, str) and (value.startswith(("/", "~", "file:")) or ":\\" in value):
        raise ValueError("absolute path found in exported metadata")
    return value

def export(args):
    target = Path(args.output).expanduser().resolve()
    if target.exists():
        raise FileExistsError("output directory must not already exist")
    checkpoint = Path(args.checkpoint)
    checkpoint_sha = sha256(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    fingerprints = payload["asset_fingerprints"]
    for name, path in (("taxonomy_encoder", args.taxonomy_asset), ("cooccurrence_asset", args.cooccurrence_asset)):
        if fingerprints.get(name) != sha256(path):
            raise ValueError("checkpoint prior fingerprint mismatch: " + name)
    raw_pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    if fingerprints.get("taxonomy_pool") != raw_pool["pool_fingerprint"]:
        raise ValueError("checkpoint taxonomy pool mismatch")
    reference = Path(args.reference)
    nodes = Path(args.nodes)
    if sha256(reference) != raw_pool["reference"]["sha256"] or sha256(nodes) != raw_pool["assets"]["nodes"]["sha256"]:
        raise ValueError("reference or node content does not match the source pool")
    vocabulary = json.loads(Path(args.vocabulary).read_text(encoding="utf-8"))
    if fingerprints.get("data_task_vocabulary") != vocabulary["task_fingerprint"] or fingerprints.get("data_identity_registry") != vocabulary["data_identity_fingerprint"]:
        raise ValueError("checkpoint vocabulary fingerprint mismatch")
    tax = torch.load(args.taxonomy_asset, map_location="cpu", weights_only=False)
    co = torch.load(args.cooccurrence_asset, map_location="cpu", weights_only=False)
    corpus_path = Path(args.cooccurrence_corpus)
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    if co.get("corpus", {}).get("manifest_sha256") != sha256(corpus_path):
        raise ValueError("co-occurrence corpus content hash mismatch")
    if corpus.get("sample_id_field") != "sample_id" or corpus.get("data_identity_field") != "data_taxon_key":
        raise ValueError("co-occurrence corpus identity fields are invalid")
    for asset in (tax, co):
        if asset.get("pool_fingerprint") != raw_pool["pool_fingerprint"] or asset.get("reference_sha256") != raw_pool["reference"]["sha256"]:
            raise ValueError("prior and reference pool do not match")
    config = GutMIMConfig(**payload["config"]["config"]["model"])
    target.mkdir(parents=True)
    (target / "assets").mkdir()
    write_json(target / "config.json", dataclasses.asdict(config))
    write_json(target / "processing.json", {"max_length": config.max_len, "clr_epsilon": 1e-12,
               "taxonomy_source": args.taxonomy_source, "aliases": {}})
    node_payload = json.loads(nodes.read_text(encoding="utf-8"))
    write_json(target / "assets/nodes.json", {"pool_fingerprint": raw_pool["pool_fingerprint"],
               "nodes": [{key: row[key] for key in ("reference_node_id", "depth", "labels", "normalized_labels", "reference_level_ids", "path_node_ids")} for row in node_payload["nodes"]]})
    pool = {"schema": "gutmim.taxonomy_pool", "ranks": raw_pool["ranks"],
            "special_tokens": raw_pool["special_tokens"], "class_counts": raw_pool["class_counts"],
            "pool_fingerprint": raw_pool["pool_fingerprint"],
            "reference": {key: raw_pool["reference"][key] for key in ("sha256", "parser_fingerprint")},
            "assets": {"nodes": {"path": "nodes.json", "sha256": sha256(target / "assets/nodes.json")},
                       "encoder": {"path": "taxonomy.pt"}}}
    write_json(target / "assets/pool.json", pool)
    vocabulary = clean(vocabulary)
    definition = {key: value for key, value in vocabulary.items() if key not in {"data_identity_registry", "task_fingerprint"}}
    vocabulary["task_fingerprint"] = hashlib.sha256(json.dumps(definition, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    write_json(target / "assets/vocabulary.json", vocabulary)
    tax_out = {key: tax[key] for key in ("pool_fingerprint", "reference_sha256", "parser_fingerprint", "node_embeddings")}
    tax_out["schema"] = "gutmim.taxonomy_encoder"
    co_out = {key: co[key] for key in ("pool_fingerprint", "reference_sha256", "parser_fingerprint", "data_taxon_keys", "cooccurrence_ids", "embeddings", "available", "corpus_fingerprint", "vocabulary_fingerprint")}
    co_out.update(schema="gutmim.cooccurrence_encoder", identity_contract=IDENTITY_CONTRACT)
    torch.save(tax_out, target / "assets/taxonomy.pt")
    torch.save(co_out, target / "assets/cooccurrence.pt")
    weights = payload["model_state_dict"]
    if not all(isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in weights.items()):
        raise ValueError("model state must contain only tensor weights")
    torch.save({key: value.detach().cpu().clone() for key, value in weights.items()}, target / "model.pt")
    write_json(target / "manifest.json", {"schema": "gutmim.inference_bundle",
               "source_weights_sha256": checkpoint_sha,
               "files": {name: sha256(target / name) for name in sorted(REQUIRED_FILES)}})
    validate_bundle(target)
    TaxonomyPool.load(target / "assets/pool.json")
    TaskVocabulary.load(target / "assets/vocabulary.json")
    from gutmim import GutMIMModel
    GutMIMModel.from_pretrained(target)
    print("Portable model bundle exported and strictly loaded.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "pool", "nodes", "reference", "vocabulary", "taxonomy-asset", "cooccurrence-asset", "cooccurrence-corpus", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--taxonomy-source", choices=["SILVA", "HMC"], default="SILVA")
    export(parser.parse_args())

if __name__ == "__main__":
    main()
