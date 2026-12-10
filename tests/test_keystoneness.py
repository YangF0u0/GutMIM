"""Attention normalization, allocation conservation, aggregation and hook lifetime."""
import types
import unittest
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from gutmim.attention import PerformerAttentionCollector,member_importance
from gutmim.decomposition import components_from_named_gates,SOURCES
from gutmim.keystoneness import KeystonenessResult,validate_rows

class FakeAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.fast_attention=None
        self.to_q=self.to_k=lambda x:x
        self.heads=self.global_heads=1
    def forward(self,x,**kwargs):
        return x

def rows():
    result=[]
    for key,k,path,nodes in (("a",0.4,["d","p","c","o","family_a","shared"],[1,2,3,4,5,6]),
                             ("b",0.35,["d","p","c","o","family_b","shared"],[1,2,3,4,7,8]),
                             ("c",0.25,["d","p"],[1,2])):
        result.append(dict(sample_id="s",taxon_key=key,token_keys=[key],reference_path=path,reference_node_path=nodes,K=k,
            **{"C_"+source:k*weight for source,weight in zip(SOURCES,(0.2,0.3,0.5))},
            cooccurrence_available_token_count=1,taxonomy_prior_available_token_count=1,identity_residual_available_token_count=1))
    return result

class KeystonenessTests(unittest.TestCase):
    def test_incoming_attention_excludes_pad_queries(self):
        matrix=torch.tensor([[[[0.2,0.8,0],[0.6,0.4,0],[0.99,0.01,0]]]])
        k=member_importance([("layer",matrix)],torch.tensor([[True,True,False]]),torch.tensor([[1,1,0]]))
        torch.testing.assert_close(k,torch.tensor([[0.4,0.6,0]]))

    def test_named_gates_are_order_independent(self):
        k=np.array([[0.4,0.6,0]])
        gates=np.array([[[0.3,0.5,0.2],[0.3,0.5,0.2],[0,0,0]]])
        c=components_from_named_gates(k,gates,("taxonomy","abundance","cooccurrence"),np.array([[True,True,False]]))
        np.testing.assert_allclose(c["taxonomy"],k*0.3)
        np.testing.assert_allclose(sum(c.values()),k)

    def test_invalid_gate_normalization_rejected(self):
        with self.assertRaises(AssertionError):
            components_from_named_gates(np.array([[1.0]]),np.array([[[1.0,1.0,1.0]]]),SOURCES,np.array([[True]]))

    def test_context_manager_restores_forward_on_failure(self):
        model=nn.Sequential(FakeAttention())
        with patch.object(PerformerAttentionCollector,"_effective_matrix",return_value=torch.ones(1,1,1,1)),patch("gutmim.attention._safe_performer_attention_forward",side_effect=RuntimeError("expected")):
            with self.assertRaisesRegex(RuntimeError,"expected"):
                with PerformerAttentionCollector(model):
                    model(torch.ones(1,1,1))
        self.assertNotIn("forward",model[0].__dict__)

    def test_existing_forward_and_layer_selection_restored(self):
        model=nn.Sequential(FakeAttention(),FakeAttention())
        model[1].forward=types.MethodType(lambda self,x,**kwargs:x+1,model[1])
        original=model[1].__dict__["forward"]
        with PerformerAttentionCollector(model,layers=[-1]) as collector:
            self.assertEqual(collector.layer_names,("1",))
        self.assertIs(model[1].__dict__["forward"],original)
        with self.assertRaises(ValueError):
            with PerformerAttentionCollector(model,layers=[-1,1]):
                pass
        self.assertIs(model[1].__dict__["forward"],original)

    def test_homonymous_genera_stay_separate(self):
        result=KeystonenessResult(rows(),[],{"aggregation_level":"token"})
        genus=result.aggregate(rank="genus")
        self.assertEqual(len(genus.rows),3)
        self.assertEqual(sum(row["resolved_at_rank"] for row in genus.rows),2)
        self.assertEqual(len({row["taxon_key"] for row in genus.rows}),3)
        validate_rows(genus.rows)

    def test_aggregation_conserves_k_and_components(self):
        result=KeystonenessResult(rows(),[],{"aggregation_level":"token"}).aggregate(rank="domain")
        self.assertEqual(len(result.rows),1)
        self.assertAlmostEqual(result.rows[0]["K"],1)
        self.assertAlmostEqual(sum(result.rows[0]["C_"+source] for source in SOURCES),1)

    def test_topk_does_not_renormalize_or_mutate(self):
        result=KeystonenessResult(rows(),[],{"aggregation_level":"token"})
        top=result.rank(top_k=1)
        self.assertEqual(len(top),1)
        self.assertEqual(top[0]["K"],0.4)
        self.assertEqual(len(result.rows),3)
        with self.assertRaises(ValueError):
            result.rank(top_k=0)

if __name__=="__main__":
    unittest.main()
