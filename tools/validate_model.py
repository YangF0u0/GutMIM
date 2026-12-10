"""Compute-node checks for a real, portable model bundle."""
import argparse
from pathlib import Path
import tempfile
import torch
from gutmim import GutMIMModel, GutMIMProcessor

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    processor = GutMIMProcessor.from_pretrained(args.model)
    model = GutMIMModel.from_pretrained(args.model)
    lineages = [";".join(prefix + "__" + label for prefix, label in zip(("d", "p", "c", "o", "f", "g"), node["labels"]))
                for node in processor.pool.nodes if node["depth"] == 6][:3]
    if len(lineages) < 3:
        raise ValueError("validation requires at least three complete reference lineages")
    if processor.processing["taxonomy_source"] == "HMC":
        raise ValueError("this validation fixture requires a SILVA-configured processor")
    taxonomy = dict(zip(("a", "b", "c"), lineages))
    batch = processor(abundance={"sample_a": {"a": 3, "b": 1}, "sample_b": {"c": 1}}, taxonomy=taxonomy)
    with torch.inference_mode():
        result = model.encode(batch.model_inputs)
        single = processor(abundance={"sample_b": {"c": 1}}, taxonomy=taxonomy)
        alone = model.encode(single.model_inputs)
    torch.testing.assert_close(result["hidden_states"][1, :1], alone["hidden_states"][0], rtol=1e-4, atol=1e-5)
    assert torch.isfinite(result["hidden_states"]).all()
    assert torch.count_nonzero(result["hidden_states"][~batch.model_inputs["input_mask"]]) == 0
    mask = torch.zeros_like(batch.model_inputs["input_mask"])
    mask[0, 0] = True
    reconstruction = model.reconstruct(batch.model_inputs, abundance_mask=mask, taxonomy_mask=mask)
    assert torch.isfinite(reconstruction["abundance_clr"]).all()
    with tempfile.TemporaryDirectory(prefix="gutmim-check-") as temporary:
        destination = Path(temporary) / "model"
        model.save_pretrained(destination)
        restored = GutMIMModel.from_pretrained(destination)
        with torch.inference_mode():
            repeated = restored.encode(batch.model_inputs)
        torch.testing.assert_close(result["hidden_states"], repeated["hidden_states"])
    print("Strict loading, padding isolation, reconstruction, and portable save/load passed.")

if __name__ == "__main__":
    main()
