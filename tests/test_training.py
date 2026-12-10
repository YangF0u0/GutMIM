"""Generic training semantics using tiny synthetic modules."""
import copy
from types import SimpleNamespace
import unittest
import torch
from torch import nn
from gutmim import GutMIMDataset, GutMIMForClassification, GutMIMForRegression, GutMIMTrainer, TrainingConfig, PretrainingConfig
from gutmim.pretraining import abundance_view, random_mask, GutMIMPretrainer
from test_contracts import processor

class TinyBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(d_model=4, max_len=2)
        self.projection = nn.Linear(1, 4)
        self.dropout = nn.Dropout(0.5)
        self.asset_fingerprints = {key: "synthetic" for key in ("taxonomy_pool", "taxonomy_encoder", "data_task_vocabulary", "cooccurrence_asset")}
    def forward(self, inputs):
        hidden = self.dropout(self.projection(inputs["abund_vals"].unsqueeze(-1)))
        return {"hidden_states": hidden, "input_mask": inputs["input_mask"]}

def dataset(labels=None, ids=("a", "b")):
    p = processor()
    p.vocabulary.task_node_id = lambda key: 1 if key == "x" else 0
    p.asset_fingerprints = TinyBase().asset_fingerprints
    return GutMIMDataset(p, abundance={key: {"x": i+1, "y": 1} for i, key in enumerate(ids)},
                         taxonomy={"x": "x", "y": "y"}, labels=labels)

class TrainingTests(unittest.TestCase):
    def test_invalid_config(self):
        for kwargs in ({"batch_size": 0}, {"learning_rate": float("nan")}, {"epochs": True}, {"max_steps": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                TrainingConfig(**kwargs)
        with self.assertRaises(ValueError):
            PretrainingConfig(taxonomy_loss_weight=0, abundance_loss_weight=0)

    def test_label_alignment(self):
        with self.assertRaises(ValueError):
            dataset(labels={"missing": 1})

    def test_labels_are_separate_from_inputs(self):
        data = dataset(labels={"a": 0, "b": 1})
        batch = data.collate(["b", "a"])
        self.assertEqual(batch.labels, (1, 0))
        self.assertNotIn("labels", batch.features.model_inputs)
        self.assertEqual(batch.features.sample_ids, ("b", "a"))

    def test_frozen_backbone_stays_in_eval(self):
        model = GutMIMForClassification(TinyBase(), num_classes=2, freeze_backbone=True)
        model.train()
        self.assertTrue(model.head.training)
        self.assertFalse(model.base_model.training)
        self.assertTrue(all(not value.requires_grad for value in model.base_model.parameters()))

    def test_full_finetuning_has_backbone_gradients(self):
        model = GutMIMForClassification(TinyBase(), num_classes=3, head_dropout=0)
        batch = dataset().collate(["a", "b"])
        model(batch.features.model_inputs)["logits"].square().sum().backward()
        self.assertGreater(float(model.base_model.projection.weight.grad.abs().sum()), 0)

    def test_classifier_training_predict_and_split_guard(self):
        model = GutMIMForClassification(TinyBase(), num_classes=2, head_dropout=0)
        trainer = GutMIMTrainer(model, TrainingConfig(epochs=1, batch_size=2, max_steps=1))
        data = dataset(labels={"a": 0, "b": 1})
        with self.assertRaisesRegex(ValueError, "disjoint"):
            trainer.fit(data, validation_data=data)
        before = copy.deepcopy(data.abundance)
        result = trainer.fit(data)
        self.assertEqual(result["optimizer_steps"], 1)
        prediction = trainer.predict(dataset())
        self.assertEqual(prediction["sample_ids"], ("a", "b"))
        torch.testing.assert_close(prediction["probabilities"].sum(-1), torch.ones(2))
        self.assertEqual(data.abundance, before)

    def test_regression_shape_and_label_validation(self):
        model = GutMIMForRegression(TinyBase(), num_targets=2, pooling="max")
        trainer = GutMIMTrainer(model, TrainingConfig(epochs=1, max_steps=1))
        with self.assertRaises(ValueError):
            trainer.fit(dataset(labels={"a": 1.0, "b": 2.0}))

    def test_visible_centering_removes_clr_sum_leak(self):
        values = torch.tensor([[-1.0, 0.0, 1.0]])
        inputs = {"abund_vals": values, "input_mask": torch.ones(1, 3, dtype=torch.bool)}
        mask = torch.tensor([[True, False, False]])
        view, target = abundance_view(inputs, mask)
        torch.testing.assert_close(view["abund_vals"], torch.tensor([[0.0, -0.5, 0.5]]))
        self.assertEqual(target[0, 0].item(), -1.5)
        torch.testing.assert_close(inputs["abund_vals"], values)

    def test_mask_keeps_visible_context_and_excludes_padding(self):
        valid = torch.tensor([[True, True, False], [True, False, False]])
        mask = random_mask(valid, 1.0, torch.Generator().manual_seed(7), keep_visible=True)
        self.assertEqual(mask[0].sum().item(), 1)
        self.assertEqual(mask[1].sum().item(), 0)
        self.assertFalse((mask & ~valid).any())

    def test_unsupported_taxonomy_is_counted_without_fake_targets(self):
        batch = dataset().collate(["a", "b"])
        batch.taxonomy_nodes.zero_()
        instance = SimpleNamespace(config=PretrainingConfig(abundance_loss_weight=0), device=torch.device("cpu"))
        loss, terms, counts = GutMIMPretrainer._loss(instance, batch, torch.Generator().manual_seed(7))
        self.assertIsNone(loss)
        self.assertEqual(terms, {})
        self.assertEqual(counts["taxonomy_unsupported_tokens"], 4)

if __name__ == "__main__":
    unittest.main()
