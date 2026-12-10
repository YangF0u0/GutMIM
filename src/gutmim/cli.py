"""Representations or keystoneness from explicit JSON abundance and taxonomy mappings."""
import argparse
from pathlib import Path
import torch
from gutmim import GutMIMModel, GutMIMProcessor, GutMIMKeystoneness
from gutmim.artifacts import read_json, write_json

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["encode","keystoneness"], default="encode")
    parser.add_argument("--model", required=True)
    parser.add_argument("--abundance", required=True)
    parser.add_argument("--taxonomy", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--pooling", choices=["token", "mean"])
    parser.add_argument("--model-kind", choices=["backbone","classification","regression"], default="backbone")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--rank", choices=["token","domain","phylum","class","order","family","genus"], default="token")
    parser.add_argument("--max-length", type=int)
    args = parser.parse_args()
    if args.mode == "encode" and args.pooling is None:
        parser.error("encode requires an explicit --pooling token or mean")
    if args.mode == "keystoneness" and args.pooling is not None:
        parser.error("--pooling is an encode option")
    if args.mode == "encode" and (args.model_kind != "backbone" or args.layers is not None or args.top_k is not None or args.rank != "token"):
        parser.error("model-kind, layers, top-k and rank selection belong to keystoneness")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError("output already exists")
    abundance, taxonomy = read_json(args.abundance), read_json(args.taxonomy)
    if args.mode == "keystoneness":
        analyzer = GutMIMKeystoneness.from_pretrained(args.model,model_kind=args.model_kind,device=args.device,
            batch_size=args.batch_size,layers=args.layers,max_length=args.max_length)
        result = analyzer.score(abundance=abundance,taxonomy=taxonomy)
        if args.rank != "token":
            result = result.aggregate(rank=args.rank)
        result.save(output,top_k=args.top_k)
        return
    processor = GutMIMProcessor.from_pretrained(args.model,max_length=args.max_length)
    model = GutMIMModel.from_pretrained(args.model,device=args.device)
    batch = processor(abundance=abundance,taxonomy=taxonomy).to(args.device)
    with torch.inference_mode():
        values = model.encode(batch.model_inputs,pooling="mean" if args.pooling == "mean" else None)
    if args.pooling == "mean":
        payload = {"sample_ids":batch.sample_ids,"embeddings":values.cpu().tolist()}
    else:
        payload = {"sample_ids":batch.sample_ids,"token_keys":batch.token_keys,
            "hidden_states":[row[:len(keys)].cpu().tolist() for row,keys in zip(values["hidden_states"],batch.token_keys)]}
    write_json(output,payload)

if __name__ == "__main__":
    main()
