import unittest
import torch
from gutmim import ScratchConfig
from gutmim.scratch import collect_training,fit_cooccurrence

def data():
    taxonomy={name:"d__Bacteria;p__Phylum;c__Class;o__Order;f__Family;g__"+name for name in ("alpha","beta","gamma","delta","epsilon")}
    taxonomy["partial"]="d__Bacteria;p__Phylum"
    abundance={"train_a":{"alpha":4,"beta":1,"epsilon":0.1,"partial":0.01},
               "train_b":{"alpha":1,"beta":4,"epsilon":0.1,"partial":0.01},
               "train_c":{"gamma":3,"delta":1},"train_d":{"gamma":1,"delta":3}}
    return abundance,taxonomy

class ScratchTests(unittest.TestCase):
    def test_unused_taxonomy_is_not_used(self):
        abundance,taxonomy=data()
        expected=collect_training(abundance,taxonomy,ScratchConfig())
        taxonomy["heldout"]="not a valid lineage"
        self.assertEqual(expected,collect_training(abundance,taxonomy,ScratchConfig()))
    def test_partial_identity_is_distinct(self):
        abundance,taxonomy=data()
        samples,paths=collect_training(abundance,taxonomy,ScratchConfig())
        self.assertIn(("bacteria","phylum"),paths)
        self.assertEqual(len(samples["train_a"]),4)
    def test_incomplete_only_data_is_rejected(self):
        with self.assertRaisesRegex(ValueError,"complete"):
            collect_training({"s":{"f":1}},{"f":"d__Bacteria"},ScratchConfig())
    def test_sparse_cooccurrence_uses_untruncated_presence(self):
        keys,table,available,report=fit_cooccurrence({"s1":{"a":4,"b":1,"rare":0.01},"s2":{"a":1,"b":4,"rare":0.01},"s3":{"c":1}},ScratchConfig())
        self.assertIn("rare",keys)
        self.assertTrue(report["uses_untruncated_train_presence"])
        self.assertTrue(torch.isfinite(table).all())
        self.assertFalse(available[0]);self.assertEqual(table[0].abs().sum(),0)
    def test_empty_cooccurrence_is_explicitly_unavailable(self):
        keys,table,available,report=fit_cooccurrence({"s":{"a":1}},ScratchConfig(cooccurrence_min_prevalence=2))
        self.assertEqual(keys,[]);self.assertFalse(available.any());self.assertEqual(report["ppmi_edges"],0)
    def test_invalid_parameters(self):
        for values in ({"taxonomy_steps":0},{"cooccurrence_support":-1},{"seed":True}):
            with self.subTest(values=values),self.assertRaises(ValueError):ScratchConfig(**values)
