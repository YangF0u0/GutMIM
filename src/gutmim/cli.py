"""Inference from JSON abundance and taxonomy mappings."""
import argparse
from pathlib import Path
import torch
from gutmim import GutMIMModel, GutMIMProcessor
from gutmim.artifacts import read_json, write_json

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--abundance", required=True)
    parser.add_argument("--taxonomy", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pooling", choices=["token", "mean"], required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("output already exists")
    processor = GutMIMProcessor.from_pretrained(args.model)
    model = GutMIMModel.from_pretrained(args.model, device=args.device)
    batch = processor(abundance=read_json(args.abundance), taxonomy=read_json(args.taxonomy)).to(args.device)
    with torch.inference_mode():
        values = model.encode(batch.model_inputs, pooling="mean" if args.pooling == "mean" else None)
    if args.pooling == "mean":
        payload = {"sample_ids": batch.sample_ids, "embeddings": values.cpu().tolist()}
    else:
        payload = {"sample_ids": batch.sample_ids, "token_keys": batch.token_keys,
                   "hidden_states": [row[:len(keys)].cpu().tolist() for row, keys in zip(values["hidden_states"], batch.token_keys)]}
    write_json(output, payload)

if __name__ == "__main__":
    main()
