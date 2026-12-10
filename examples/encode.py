"""Extract representations from a separately supplied model bundle."""
import argparse
import torch
from gutmim import GutMIMModel, GutMIMProcessor

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    processor = GutMIMProcessor.from_pretrained(args.model)
    model = GutMIMModel.from_pretrained(args.model)
    batch = processor(abundance={"sample_a": {"feature_a": 3.0, "feature_b": 1.0}},
                      taxonomy={"feature_a": "d__Bacteria;p__Firmicutes;c__Clostridia;o__Eubacteriales;f__Lachnospiraceae;g__Blautia",
                                "feature_b": "d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Bacteroidaceae;g__Bacteroides"})
    with torch.inference_mode():
        result = model.encode(batch.model_inputs, pooling="mean")
    print(result.shape)

if __name__ == "__main__":
    main()
