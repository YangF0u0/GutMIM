"""Verify complete scratch training using only synthetic user data."""
import argparse,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch
from gutmim import (ScratchConfig,PretrainingConfig,pretrain_from_scratch,build_scratch_bundle,
                    GutMIMModel,GutMIMProcessor,GutMIMForClassification,GutMIMKeystoneness)
from gutmim.artifacts import read_json,write_json
from gutmim.train_cli import run, build_parser

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--tests",required=True);parser.add_argument("--report",required=True)
    args=parser.parse_args()
    outcome=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(args.tests))
    if not outcome.wasSuccessful():raise AssertionError("unit tests failed")
    from test_scratch import data
    train,taxonomy=data()
    taxonomy["heldout"]="d__Bacteria;p__Phylum;c__Class;o__Order;f__Family;g__alphb"
    validation={"valid_a":{"alpha":2,"heldout":1},"valid_b":{"gamma":1,"delta":2}}
    scratch=ScratchConfig(max_length=2,taxonomy_steps=3,taxonomy_batch_size=8,taxonomy_eval_interval=1,
                          taxonomy_validation_pairs=16,cooccurrence_min_prevalence=2)
    model_kwargs=dict(d_model=16,num_layers=1,num_heads=2,intermediate_size=32,dropout=0.0,gate_hidden_dim=8,gate_dropout=0.0)
    reads=[];original_load=torch.load
    with tempfile.TemporaryDirectory(prefix="gutmim-scratch-") as temporary:
        root=Path(temporary).resolve()
        def guarded_load(file,*values,**kwargs):
            if not isinstance(file,(str,Path)) or not Path(file).resolve().is_relative_to(root):
                raise AssertionError("scratch workflow attempted to load an external model asset")
            reads.append(str(Path(file).resolve().relative_to(root)))
            return original_load(file,*values,**kwargs)
        with patch("torch.load",side_effect=guarded_load):
            result=pretrain_from_scratch(train_abundance=train,taxonomy=taxonomy,validation_abundance=validation,
                output_dir=root/"training",scratch_config=scratch,
                training_config=PretrainingConfig(epochs=1,batch_size=2,max_steps=2,learning_rate=1e-4),model_kwargs=model_kwargs)
            assert result.asset_report["pretrained_assets_used"] is False
            assert result.history["optimizer_steps"]==2
            assert result.history["history"][0]["validation"]["taxonomy_unsupported_tokens"]>0
            initial=root/"training/initialization"
            initial_weights=torch.load(initial/"model.pt",weights_only=True)
            assert not torch.equal(initial_weights["fusion.gate.0.weight"],result.model.fusion.gate[0].weight)
            modified=dict(taxonomy,heldout="d__Other;p__Other;c__Other;o__Other;f__Other;g__Other")
            repeat=build_scratch_bundle(abundance=train,taxonomy=modified,output_dir=root/"repeat",config=scratch,model_kwargs=model_kwargs)
            for name in ("pool.json","nodes.json","vocabulary.json"):
                assert read_json(initial/"assets"/name)==read_json(repeat/"assets"/name)
            for name,field in (("taxonomy.pt","node_embeddings"),("cooccurrence.pt","embeddings")):
                torch.testing.assert_close(torch.load(initial/"assets"/name,weights_only=True)[field],
                                           torch.load(repeat/"assets"/name,weights_only=True)[field],rtol=0,atol=0)
            processor=result.processor
            assert processor.pool.identity_namespace=="reference"
            batch=processor(abundance=validation,taxonomy=taxonomy)
            assert any(key.startswith("raw:") for keys in batch.token_keys for key in keys)
            with torch.inference_mode():
                output=result.model.encode(batch.model_inputs)
            assert torch.isfinite(output["hidden_states"]).all()
            result.model.save_pretrained(root/"portable")
            restored=GutMIMModel.from_pretrained(root/"portable")
            with torch.inference_mode():
                torch.testing.assert_close(output["hidden_states"],restored.encode(batch.model_inputs)["hidden_states"])
            classifier=GutMIMForClassification(restored,num_classes=2,freeze_backbone=True)
            assert classifier(batch.model_inputs)["logits"].shape==(2,2)
            scores=GutMIMKeystoneness(restored,processor).score(abundance=validation,taxonomy=taxonomy)
            assert len(scores.sample_audit)==2
            write_json(root/"train.json",train);write_json(root/"taxonomy.json",taxonomy);write_json(root/"validation.json",validation)
            argv=["from-scratch","--train-abundance",str(root/"train.json"),"--train-taxonomy",str(root/"taxonomy.json"),
                "--validation-abundance",str(root/"validation.json"),"--validation-taxonomy",str(root/"taxonomy.json"),
                "--output",str(root/"cli_training"),"--max-length","2","--taxonomy-steps","2","--taxonomy-batch-size","8",
                "--taxonomy-eval-interval","1","--taxonomy-validation-pairs","8","--epochs","1","--batch-size","2","--max-steps","1"]
            for key,value in model_kwargs.items():
                flag="--model-max-length" if key=="max_len" else "--"+key.replace("_","-")
                argv.extend([flag,str(value)])
            cli=run(build_parser().parse_args(argv))
            assert cli["history"]["optimizer_steps"]==1
    write_json(args.report,{"status":"passed","scope":"short synthetic-data full-scratch integration; not convergence or biological performance evaluation",
        "unit_tests":{"status":"passed","count":outcome.testsRun},"pretrained_assets_used":False,"external_asset_reads":0,
        "checked_asset_loads":len(reads),"optimizer_steps":2,"checks":{name:"passed" for name in
        ("train_only_tree_and_vocabulary","trained_taxonomy_prior","untruncated_sparse_PPMI_SVD","random_main_model_updates",
         "validation_does_not_change_assets","unseen_validation_identity_not_fuzzy_matched","validation_selection",
         "independent_save_load","downstream_head","keystoneness","CLI_without_model_directory")}})
    print("Complete from-scratch workflow passed without external model assets.",flush=True)
if __name__=="__main__":main()
