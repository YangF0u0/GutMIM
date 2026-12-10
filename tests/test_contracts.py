"""Synthetic input and artifact boundary checks without extra test dependencies."""
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import torch
from gutmim.artifacts import relative_file, validate_processing, validate_bundle, write_json, REQUIRED_FILES, sha256
from gutmim.processing import GutMIMProcessor

class Resolver:
    def resolve_text(self, text, **kwargs):
        return SimpleNamespace(parse_status="parsed", data_trusted_depth=6,
                               data_taxon_key=text, reference_anchor_id=1,
                               reference_match_depth=6, match_status="confirmed")

def processor():
    value = GutMIMProcessor.__new__(GutMIMProcessor)
    value.resolver = Resolver()
    value.vocabulary = SimpleNamespace(data_taxon_id_by_key={"x": 1, "y": 2}, residual_id=lambda key: 0)
    value.key_to_id = {"x": 1}
    value.available = torch.tensor([False, True])
    value.processing = {"max_length": 2, "clr_epsilon": 1e-12, "taxonomy_source": "SILVA", "aliases": {}}
    return value

class ContractTests(unittest.TestCase):
    def test_duplicate_merge_and_single_clr(self):
        result = processor()(abundance={"sample": {"a": 1, "b": 3, "c": 1}}, taxonomy={"a": "x", "b": "x", "c": "y"})
        self.assertEqual(result.token_keys, (("x", "y"),))
        expected = torch.tensor([[math.log(4) / 2, -math.log(4) / 2]])
        torch.testing.assert_close(result.model_inputs["abund_vals"], expected)

    def test_topk_ties_and_padding(self):
        p = processor()
        p.processing["max_length"] = 1
        result = p(abundance={"sample": {"b": 1, "a": 1}}, taxonomy={"a": "x", "b": "y"})
        self.assertEqual(result.token_keys, (("x",),))
        self.assertEqual(result.model_inputs["abund_vals"].item(), 0)
        result = processor()(abundance={"a": {"x": 2, "y": 1}, "b": {"x": 1}}, taxonomy={"x": "x", "y": "y"})
        self.assertFalse(result.model_inputs["input_mask"][1, 1])
        self.assertTrue(all(value[1, 1] == 0 for value in result.model_inputs.values()))

    def test_invalid_abundance(self):
        for bad in (-1, float("nan"), float("inf"), True):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                processor()(abundance={"sample": {"a": bad}}, taxonomy={"a": "x"})

    def test_artifact_path_boundary(self):
        with tempfile.TemporaryDirectory(prefix="gutmim-path-") as temporary:
            for path in ("../escape", "/absolute", "C:/private", "a\\b"):
                with self.subTest(path=path), self.assertRaises(ValueError):
                    relative_file(temporary, path)

    def test_invalid_clr_configuration(self):
        with self.assertRaises(ValueError):
            validate_processing({"max_length": 512, "clr_epsilon": float("nan"), "taxonomy_source": "SILVA", "aliases": {}})

    def test_bundle_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="gutmim-hash-") as temporary:
            root = Path(temporary)
            for name in REQUIRED_FILES:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"synthetic")
            write_json(root / "processing.json", processor().processing)
            write_json(root / "manifest.json", {"schema": "gutmim.inference_bundle",
                       "files": {name: sha256(root / name) for name in REQUIRED_FILES}})
            validate_bundle(root)
            (root / "model.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                validate_bundle(root)

    def test_taxonomy_mask_hides_identity_without_changing_batch(self):
        from gutmim.modeling import GutMIMModel
        batch = processor()(abundance={"s": {"a": 2, "b": 1}}, taxonomy={"a": "x", "b": "y"})
        before = {key: value.clone() for key, value in batch.model_inputs.items()}
        mask = torch.tensor([[True, False]])
        class FakeModel:
            training = False
            def __call__(self, values):
                for key in ("data_taxon_ids", "data_residual_ids", "reference_anchor_id", "reference_match_depth", "cooccurrence_id", "co_available"):
                    if values[key][0, 0] != 0:
                        raise AssertionError("target identity was retained")
                if not values["taxonomy_task_mask"][0, 0] or not values["cooccurrence_task_mask"][0, 0]:
                    raise AssertionError("prior branch was not masked")
                raise RuntimeError("checked masked inputs")
        with self.assertRaisesRegex(RuntimeError, "checked masked inputs"):
            GutMIMModel.reconstruct(FakeModel(), batch.model_inputs, taxonomy_mask=mask)
        for key in before:
            torch.testing.assert_close(before[key], batch.model_inputs[key])

if __name__ == "__main__":
    unittest.main()
