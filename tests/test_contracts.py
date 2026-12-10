"""Meaningful input and artifact boundary checks using synthetic data only."""
import math
from types import SimpleNamespace
import pytest
import torch
from gutmim.artifacts import relative_file, validate_processing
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

def test_duplicate_merge_and_single_clr():
    result = processor()(abundance={"sample": {"a": 1, "b": 3, "c": 1}}, taxonomy={"a": "x", "b": "x", "c": "y"})
    assert result.token_keys == (("x", "y"),)
    expected = torch.tensor([[math.log(4) / 2, -math.log(4) / 2]])
    torch.testing.assert_close(result.model_inputs["abund_vals"], expected)

def test_topk_ties_and_padding():
    p = processor()
    p.processing["max_length"] = 1
    result = p(abundance={"sample": {"b": 1, "a": 1}}, taxonomy={"a": "x", "b": "y"})
    assert result.token_keys == (("x",),)
    assert result.model_inputs["abund_vals"].item() == 0
    result = processor()(abundance={"a": {"x": 2, "y": 1}, "b": {"x": 1}}, taxonomy={"x": "x", "y": "y"})
    assert not result.model_inputs["input_mask"][1, 1]
    assert all(value[1, 1] == 0 for value in result.model_inputs.values())

@pytest.mark.parametrize("bad", [-1, float("nan"), float("inf"), True])
def test_invalid_abundance(bad):
    with pytest.raises(ValueError):
        processor()(abundance={"sample": {"a": bad}}, taxonomy={"a": "x"})

@pytest.mark.parametrize("path", ["../escape", "/absolute", "C:/private", "a\\b"])
def test_artifact_path_boundary(tmp_path, path):
    with pytest.raises(ValueError):
        relative_file(tmp_path, path)

def test_invalid_clr_configuration():
    with pytest.raises(ValueError):
        validate_processing({"max_length": 512, "clr_epsilon": float("nan"), "taxonomy_source": "SILVA", "aliases": {}})

def test_taxonomy_mask_hides_identity_without_changing_batch():
    from gutmim.modeling import GutMIMModel
    batch = processor()(abundance={"s": {"a": 2, "b": 1}}, taxonomy={"a": "x", "b": "y"})
    before = {key: value.clone() for key, value in batch.model_inputs.items()}
    mask = torch.tensor([[True, False]])
    class FakeModel:
        training = False
        def __call__(self, values):
            for key in ("data_taxon_ids", "data_residual_ids", "reference_anchor_id", "reference_match_depth", "cooccurrence_id", "co_available"):
                assert values[key][0, 0] == 0
            assert values["taxonomy_task_mask"][0, 0]
            assert values["cooccurrence_task_mask"][0, 0]
            raise RuntimeError("checked masked inputs")
    with pytest.raises(RuntimeError, match="checked masked inputs"):
        GutMIMModel.reconstruct(FakeModel(), batch.model_inputs, taxonomy_mask=mask)
    for key in before:
        torch.testing.assert_close(before[key], batch.model_inputs[key])
