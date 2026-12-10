"""Short compute-node training checks with synthetic labels and frozen reference assets."""
import argparse
import gc
from pathlib import Path
import tempfile
import unittest
import torch
from gutmim import (GutMIMDataset, GutMIMModel, GutMIMProcessor, GutMIMConfig,
                    GutMIMForClassification, GutMIMForRegression, GutMIMTrainer,
                    TrainingConfig, GutMIMPretrainer, PretrainingConfig)
from gutmim.artifacts import read_json, sha256, write_json

def require(value, message):
    if not bool(value):
        raise AssertionError(message)

def fixture(processor, labels=None, validation=False, unknown=False):
    keys = [key for key in processor.vocabulary.manifest["train_data_taxon_keys"]
            if len(processor.vocabulary.data_path_by_key[key]) == 6][:3]
    prefixes = ("d", "p", "c", "o", "f", "g")
    taxonomy = {name: ";".join(prefix+"__"+label for prefix, label in zip(prefixes, processor.vocabulary.data_path_by_key[key]))
                for name, key in zip(("a", "b", "c"), keys)}
    ids = ("valid_a", "valid_b") if validation else ("train_a", "train_b")
    abundance = {ids[0]: {"a": 3.0, "b": 1.0}, ids[1]: {"a": 1.0, "c": 3.0}}
    if unknown:
        taxonomy["novel"] = "d__Bacteria;p__NovelPhylum;c__NovelClass;o__NovelOrder;f__NovelFamily;g__NovelGenus"
        abundance[ids[0]]["novel"] = 0.5
    return GutMIMDataset(processor, abundance=abundance, taxonomy=taxonomy,
                         labels=None if labels is None else dict(zip(ids, labels)))

def tiny_config(model_dir):
    values = read_json(Path(model_dir)/"config.json")
    values.update(d_model=16, num_layers=1, num_heads=2, intermediate_size=32, dropout=0.0,
                  gate_hidden_dim=8, gate_dropout=0.0)
    return GutMIMConfig(**values)

def classification_case(model_dir, processor, directory):
    model = GutMIMForClassification.from_pretrained(model_dir, num_classes=2, freeze_backbone=True, head_hidden_dim=8, head_dropout=0)
    backbone_before = model.base_model.fusion.gate[0].weight.detach().clone()
    head_before = model.head[0].weight.detach().clone()
    trainer = GutMIMTrainer(model, TrainingConfig(epochs=2, batch_size=2, max_steps=1))
    data, validation = fixture(processor, [0, 1]), fixture(processor, [0, 1], validation=True)
    fit = trainer.fit(data, validation_data=validation, output_dir=directory/"classifier")
    prediction = trainer.predict(validation)
    require(torch.equal(backbone_before, model.base_model.fusion.gate[0].weight), "frozen backbone changed")
    require(not torch.equal(head_before, model.head[0].weight), "classification head did not train")
    restored = GutMIMForClassification.from_finetuned(directory/"classifier/model")
    repeated = GutMIMTrainer(restored).predict(validation)
    torch.testing.assert_close(prediction["probabilities"], repeated["probabilities"])
    return {"status":"passed", "optimizer_steps":fit["optimizer_steps"], "prediction_shape":list(prediction["probabilities"].shape),
            "frozen_backbone_unchanged":True, "save_load":"passed", "selection":fit["selection"]}

def regression_case(model_dir, processor, directory):
    model = GutMIMForRegression.from_pretrained(model_dir, num_targets=2, freeze_backbone=True, pooling="max", head_dropout=0)
    trainer = GutMIMTrainer(model, TrainingConfig(epochs=1, batch_size=2, max_steps=1), regression_loss="huber")
    data = fixture(processor, [[0.5, 2.0], [1.5, -1.0]])
    fit = trainer.fit(data)
    prediction = trainer.predict(data)
    require(torch.isfinite(prediction["predictions"]).all(), "regression predictions not finite")
    model.save_pretrained(directory/"regressor")
    restored = GutMIMForRegression.from_finetuned(directory/"regressor")
    repeated = GutMIMTrainer(restored).predict(data)
    torch.testing.assert_close(prediction["predictions"], repeated["predictions"])
    return {"status":"passed", "optimizer_steps":fit["optimizer_steps"], "prediction_shape":list(prediction["predictions"].shape),
            "save_load":"passed", "metrics":trainer.evaluate(data)}

def multilabel_case(model_dir, processor, directory):
    base = GutMIMModel.from_assets(model_dir, config=tiny_config(model_dir), seed=7)
    model = GutMIMForClassification(base, num_classes=3, multilabel=True, head_dropout=0)
    before = base.fusion.gate[0].weight.detach().clone()
    trainer = GutMIMTrainer(model, TrainingConfig(epochs=1, batch_size=2, max_steps=1), positive_weights=[1,2,1])
    data = fixture(processor, [[1,0,1], [0,1,0]])
    fit = trainer.fit(data)
    require(not torch.equal(before, base.fusion.gate[0].weight), "full fine-tuning did not update the backbone")
    prediction = trainer.predict(data, threshold=0.4)
    model.save_pretrained(directory/"multilabel")
    restored = GutMIMForClassification.from_finetuned(directory/"multilabel")
    torch.testing.assert_close(prediction["probabilities"], GutMIMTrainer(restored).predict(data)["probabilities"])
    return {"status":"passed", "optimizer_steps":fit["optimizer_steps"], "prediction_shape":list(prediction["predictions"].shape),
            "backbone_updated":True, "save_load":"passed"}

def random_pretraining_case(model_dir, processor, directory):
    model = GutMIMModel.from_assets(model_dir, config=tiny_config(model_dir), seed=7)
    before = model.fusion.gate[0].weight.detach().clone()
    trainer = GutMIMPretrainer(model, PretrainingConfig(epochs=2, batch_size=2, max_steps=2, learning_rate=1e-4))
    data = fixture(processor, unknown=True)
    fit = trainer.fit(data, validation_data=fixture(processor, validation=True), output_dir=directory/"pretraining")
    require(not torch.equal(before, model.fusion.gate[0].weight), "pretraining did not update the model")
    require(fit["history"][0]["train"]["taxonomy_unsupported_tokens"] > 0, "unknown identity was not reported")
    restored = GutMIMModel.from_pretrained(directory/"pretraining/model")
    batch = data.collate(list(data.sample_ids))
    with torch.inference_mode():
        torch.testing.assert_close(model(batch.features.model_inputs)["hidden_states"], restored(batch.features.model_inputs)["hidden_states"])
    return {"status":"passed", "optimizer_steps":fit["optimizer_steps"], "unknown_identity_reporting":"passed", "save_load":"passed",
            "training":fit["history"][-1]["train"]}

def continued_pretraining_case(model_dir, processor):
    model = GutMIMModel.from_pretrained(model_dir)
    before = model.fusion.gate[0].weight.detach().clone()
    fit = GutMIMPretrainer(model, PretrainingConfig(epochs=1,batch_size=2,max_steps=1,learning_rate=1e-6)).fit(fixture(processor))
    require(not torch.equal(before, model.fusion.gate[0].weight), "continued pretraining did not update real model weights")
    return {"status":"passed", "optimizer_steps":fit["optimizer_steps"], "training":fit["history"][0]["train"]}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tests", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.discover(args.tests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful(), "unit tests failed")
    source_hash = sha256(Path(args.model)/"model.pt")
    processor = GutMIMProcessor.from_pretrained(args.model)
    cases = {}
    with tempfile.TemporaryDirectory(prefix="gutmim-training-") as temporary:
        directory = Path(temporary)
        for name, function in (("classification",classification_case),("regression",regression_case),
                               ("multilabel",multilabel_case),("random_pretraining",random_pretraining_case)):
            cases[name] = function(args.model,processor,directory)
            gc.collect()
            print(name + " passed", flush=True)
        cases["continued_pretraining"] = continued_pretraining_case(args.model,processor)
    require(source_hash == sha256(Path(args.model)/"model.pt"), "published source checkpoint was changed")
    write_json(args.report,{"status":"passed","scope":"short synthetic-data integration checks, not task performance evaluation",
               "unit_tests":{"status":"passed","count":result.testsRun},"source_model_unchanged":True,
               "source_model_sha256":source_hash,"cases":cases})
    print("All generic training integration checks passed.",flush=True)

if __name__ == "__main__":
    main()
