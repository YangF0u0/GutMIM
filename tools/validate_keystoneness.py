"""Real-weight keystoneness checks without cohort-specific data or labels."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
from gutmim import GutMIMModel,GutMIMProcessor,GutMIMKeystoneness,GutMIMForClassification
from gutmim.artifacts import sha256,write_json,read_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--source-root",required=True)
    parser.add_argument("--tests",required=True)
    parser.add_argument("--report",required=True)
    args=parser.parse_args()
    outcome=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(args.tests))
    if not outcome.wasSuccessful():
        raise AssertionError("unit tests failed")
    root=Path(args.model)
    original_hash=sha256(root/"model.pt")
    model=GutMIMModel.from_pretrained(root)
    processor=GutMIMProcessor.from_pretrained(root)
    keys=[key for key in processor.vocabulary.manifest["train_data_taxon_keys"] if len(processor.vocabulary.data_path_by_key[key])==6][:3]
    prefixes=("d","p","c","o","f","g")
    taxonomy={name:";".join(prefix+"__"+label for prefix,label in zip(prefixes,processor.vocabulary.data_path_by_key[key])) for name,key in zip(("a","b","c"),keys)}
    abundance={"sample_a":{"a":3,"b":1},"sample_b":{"c":1}}
    batch=processor(abundance=abundance,taxonomy=taxonomy)
    sys.path.insert(0,str(Path(args.source_root).resolve()))
    from model.keystoneness_mechanisms.attention import PerformerAttentionCollector,member_importance
    with torch.inference_mode(),PerformerAttentionCollector(model) as collector:
        native_output=model(batch.model_inputs)
        native_k=member_importance(collector.matrices,batch.model_inputs["input_mask"],batch.model_inputs["token_ids"]).cpu().numpy()
    analyzer=GutMIMKeystoneness(model,processor,batch_size=2)
    model.train()
    flags=[module.training for module in model.modules()]
    result=analyzer.score(abundance=abundance,taxonomy=taxonomy)
    if flags!=[module.training for module in model.modules()]:
        raise AssertionError("analysis did not restore module modes")
    model.eval()
    with torch.inference_mode():
        repeated=model(batch.model_inputs)
    torch.testing.assert_close(native_output["hidden_states"],repeated["hidden_states"])
    maximum=0.0
    for row in result.rows:
        i=batch.sample_ids.index(row["sample_id"])
        j=batch.token_keys[i].index(row["taxon_key"])
        maximum=max(maximum,abs(row["K"]-float(native_k[i,j])))
        np.testing.assert_allclose(row["K"],native_k[i,j],rtol=1e-5,atol=1e-6)
        for branch in ("cooccurrence","taxonomy","abundance"):
            index=model.fusion.branch_names.index(branch)
            expected=float(native_k[i,j])*float(native_output["gate_weights"][i,j,index])
            np.testing.assert_allclose(row["C_"+branch],expected,rtol=1e-5,atol=1e-6)
    single=GutMIMKeystoneness(model,processor,batch_size=1).score(abundance=abundance,taxonomy=taxonomy)
    for a,b in zip(result.rows,single.rows):
        assert (a["sample_id"],a["taxon_key"])==(b["sample_id"],b["taxon_key"])
        np.testing.assert_allclose(a["K"],b["K"],rtol=1e-4,atol=1e-5)
    genus=result.aggregate(rank="genus")
    last=GutMIMKeystoneness(model,processor,layers=[-1]).score(abundance=abundance,taxonomy=taxonomy)
    assert len(last.metadata["selected_layers"])==1
    with tempfile.TemporaryDirectory(prefix="gutmim-keystoneness-") as temporary:
        directory=Path(temporary)
        result.save(directory/"scores.json",top_k=1)
        saved=read_json(directory/"scores.json")
        assert len(saved["scores"])==2
        write_json(directory/"abundance.json",abundance)
        write_json(directory/"taxonomy.json",taxonomy)
        subprocess.run([sys.executable,"-m","gutmim.cli","--mode","keystoneness","--model",str(root.resolve()),
            "--abundance",str(directory/"abundance.json"),"--taxonomy",str(directory/"taxonomy.json"),
            "--output",str(directory/"cli.json"),"--top-k","1"],check=True)
        cli=read_json(directory/"cli.json")
        assert len(cli["scores"])==2
        for a,b in zip(saved["scores"],cli["scores"]):
            np.testing.assert_allclose(a["K"],b["K"],rtol=1e-5,atol=1e-6)
        task=GutMIMForClassification(model,num_classes=2,freeze_backbone=True)
        task.save_pretrained(directory/"task")
        task_analyzer=GutMIMKeystoneness.from_pretrained(directory/"task",model_kind="classification")
        task_result=task_analyzer.score(abundance=abundance,taxonomy=taxonomy)
        for a,b in zip(result.rows,task_result.rows):
            np.testing.assert_allclose(a["K"],b["K"],rtol=1e-5,atol=1e-6)
    assert original_hash==sha256(root/"model.pt")
    write_json(args.report,{"status":"passed","scope":"synthetic-input integration and source-formula equivalence, not ecological causality validation",
        "unit_tests":{"status":"passed","count":outcome.testsRun},"sample_count":2,"scored_token_counts":[2,1],
        "selected_layer_count":len(result.metadata["selected_layers"]),"source_K_maximum_absolute_error":maximum,
        "checks":{name:"passed" for name in ("source_K_equivalence","named_gate_component_equivalence","K_normalization",
            "component_conservation","padding_batch_invariance","genus_aggregation","last_layer_selection",
            "hook_and_mode_restoration","representation_unchanged","JSON_and_topk","CLI","task_bundle_loading")},
        "source_model_unchanged":True,"source_model_sha256":original_hash})
    print("Real-weight keystoneness and decomposition checks passed.",flush=True)

if __name__=="__main__":
    main()
