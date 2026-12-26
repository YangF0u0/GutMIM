"""Inference checks, with an optional trusted source-model comparison."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import torch
from gutmim import GutMIMModel, GutMIMProcessor
from gutmim.artifacts import sha256, write_json, validate_bundle

def require(condition, message):
    if not bool(condition):
        raise AssertionError(message)

def compare_source(settings, source_root, batch, packaged_model):
    sys.path.insert(0, str(Path(source_root).resolve()))
    from model.config import ModelConfig
    from model.pretrain_model import GutTUMPretrainModel
    checkpoint = torch.load(settings["checkpoint"], map_location="cpu", weights_only=False)
    cfg = ModelConfig(**checkpoint["config"]["config"]["model"])
    source = GutTUMPretrainModel(cfg, pool_manifest=settings["pool"], taxonomy_asset=settings["taxonomy_asset"],
                               data_task_vocabulary=settings["vocabulary"], cooccurrence_asset=settings["cooccurrence_asset"],
                               cooccurrence_corpus=settings["cooccurrence_corpus"])
    source.load_state_dict(checkpoint["model_state_dict"], strict=True)
    require(dict(source.asset_fingerprints) == dict(checkpoint["asset_fingerprints"]), "source checkpoint asset mismatch")
    source.eval()
    errors = {}
    with torch.inference_mode():
        original = source(batch.model_inputs)
        packaged = packaged_model(batch.model_inputs)
        for name in ("hidden_states", "abundance_prediction", "gate_weights"):
            torch.testing.assert_close(original[name], packaged[name], rtol=1e-5, atol=1e-6)
            errors[name] = float((original[name] - packaged[name]).abs().max())
    return {"status": "passed", "maximum_absolute_error": errors,
            "source_checkpoint_sha256": sha256(settings["checkpoint"])}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--report")
    for flag in ('checkpoint', 'pool', 'taxonomy', 'vocabulary', 'cooccurrence', 'corpus'):
        parser.add_argument('--source-' + flag)
    parser.add_argument("--source-root")
    args = parser.parse_args()
    fields = {'checkpoint': args.source_checkpoint, 'pool': args.source_pool,
              'taxonomy_asset': args.source_taxonomy, 'vocabulary': args.source_vocabulary,
              'cooccurrence_asset': args.source_cooccurrence, 'cooccurrence_corpus': args.source_corpus}
    values = [args.source_root, *fields.values()]
    if any(values) and not all(values):
        parser.error('source comparison requires --source-root and all six --source-* asset paths')
    processor = GutMIMProcessor.from_pretrained(args.model)
    model = GutMIMModel.from_pretrained(args.model)
    paths = [processor.vocabulary.data_path_by_key[key]
             for key in processor.vocabulary.manifest["train_data_taxon_keys"]
             if len(processor.vocabulary.data_path_by_key[key]) == 6][:3]
    require(len(paths) == 3, "validation requires three complete trained identities")
    require(processor.processing["taxonomy_source"] == "SILVA", "validation requires SILVA processing")
    prefixes = ("d", "p", "c", "o", "f", "g")
    lineages = [";".join(prefix + "__" + label for prefix, label in zip(prefixes, path)) for path in paths]
    taxonomy = dict(zip(("a", "b", "c"), lineages))
    batch = processor(abundance={"sample_a": {"a": 3, "b": 1}, "sample_b": {"c": 1}}, taxonomy=taxonomy)
    with torch.inference_mode():
        result = model.encode(batch.model_inputs)
        pooled = model.encode(batch.model_inputs, pooling="mean")
        single = processor(abundance={"sample_b": {"c": 1}}, taxonomy=taxonomy)
        alone = model.encode(single.model_inputs)
    torch.testing.assert_close(result["hidden_states"][1, :1], alone["hidden_states"][0], rtol=1e-4, atol=1e-5)
    require(torch.isfinite(result["hidden_states"]).all(), "nonfinite token embedding")
    require(torch.isfinite(pooled).all(), "nonfinite sample embedding")
    require(torch.count_nonzero(result["hidden_states"][~batch.model_inputs["input_mask"]]) == 0, "PAD embeddings must be zero")
    mask = torch.zeros_like(batch.model_inputs["input_mask"])
    mask[0, 0] = True
    reconstruction = model.reconstruct(batch.model_inputs, abundance_mask=mask, taxonomy_mask=mask)
    require(torch.isfinite(reconstruction["abundance_clr"]).all(), "nonfinite abundance prediction")
    require(torch.isfinite(reconstruction["taxonomy_log_scores"]).any(dim=-1).all(), "no legal taxonomy reconstruction")
    with tempfile.TemporaryDirectory(prefix="gutmim-check-") as temporary:
        destination = Path(temporary) / "model"
        model.save_pretrained(destination)
        restored = GutMIMModel.from_pretrained(destination)
        with torch.inference_mode():
            repeated = restored.encode(batch.model_inputs)
        torch.testing.assert_close(result["hidden_states"], repeated["hidden_states"])
    report = {"status": "passed", "input": "synthetic abundances on three frozen training-reference identities",
              "sample_count": len(batch.sample_ids), "real_token_counts": [len(keys) for keys in batch.token_keys],
              "token_embedding_shape": list(result["hidden_states"].shape), "sample_embedding_shape": list(pooled.shape),
              "checks": {"strict_loading": "passed", "finite_embeddings": "passed", "padding_isolation": "passed",
                         "masked_abundance_reconstruction": "passed", "masked_taxonomy_reconstruction": "passed",
                         "relocated_save_load": "passed"},
              "bundle_manifest_sha256": sha256(Path(args.model) / "manifest.json")}
    if args.source_root:
        report["source_equivalence"] = compare_source(fields, args.source_root, batch, model)
    if args.report:
        write_json(args.report, report)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
