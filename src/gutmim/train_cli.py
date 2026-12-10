"""Train a generic model from an explicit user JSON configuration."""
import argparse
import json
from pathlib import Path
from gutmim import (GutMIMDataset, GutMIMModel, GutMIMProcessor, GutMIMConfig,
                    GutMIMForClassification, GutMIMForRegression, GutMIMTrainer,
                    TrainingConfig, GutMIMPretrainer, PretrainingConfig)
from gutmim.artifacts import read_json

def run(config_path):
    config_path = Path(config_path).expanduser().resolve()
    config = read_json(config_path)
    allowed = {"mode", "model_dir", "initialization", "model_config", "task", "training", "objective", "train", "validation", "output_dir"}
    if set(config) - allowed or not {"mode", "model_dir", "train", "output_dir"}.issubset(config):
        raise ValueError("training configuration has missing or unsupported fields")
    def path(value):
        if not isinstance(value, str) or not value:
            raise ValueError("configuration paths must be nonempty strings")
        result = Path(value).expanduser()
        return result if result.is_absolute() else config_path.parent / result
    model_dir = path(config["model_dir"])
    processor = GutMIMProcessor.from_pretrained(model_dir)
    def dataset(value):
        if not isinstance(value, dict) or not {"abundance", "taxonomy"}.issubset(value) or set(value) - {"abundance", "taxonomy", "labels"}:
            raise ValueError("dataset configuration needs explicit abundance and taxonomy files")
        return GutMIMDataset(processor, abundance=read_json(path(value["abundance"])),
                             taxonomy=read_json(path(value["taxonomy"])),
                             labels=None if "labels" not in value else read_json(path(value["labels"])))
    train = dataset(config["train"])
    validation = None if config.get("validation") is None else dataset(config["validation"])
    mode = config["mode"]
    initialization = config.get("initialization", "pretrained")
    if mode == "pretrain":
        if config.get("task") or config.get("objective"):
            raise ValueError("pretraining objective parameters belong in training")
        settings = PretrainingConfig(**config.get("training", {}))
        if initialization == "pretrained":
            if config.get("model_config"):
                raise ValueError("model_config overrides require random initialization")
            model = GutMIMModel.from_pretrained(model_dir)
        elif initialization == "random":
            values = read_json(model_dir / "config.json")
            values.update(config.get("model_config", {}))
            model = GutMIMModel.from_assets(model_dir, config=GutMIMConfig(**values), seed=settings.seed)
        else:
            raise ValueError("initialization must be pretrained or random")
        trainer = GutMIMPretrainer(model, settings)
    else:
        if initialization != "pretrained" or config.get("model_config"):
            raise ValueError("downstream CLI initializes from an explicit pretrained backbone")
        if mode == "classification":
            model = GutMIMForClassification.from_pretrained(model_dir, **config.get("task", {}))
        elif mode == "regression":
            model = GutMIMForRegression.from_pretrained(model_dir, **config.get("task", {}))
        else:
            raise ValueError("mode must be pretrain, classification, or regression")
        trainer = GutMIMTrainer(model, TrainingConfig(**config.get("training", {})), **config.get("objective", {}))
    return trainer.fit(train, validation_data=validation, output_dir=path(config["output_dir"]))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    result = run(parser.parse_args().config)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
