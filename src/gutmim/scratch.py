"""Complete user-data pretraining: train-only assets, random model, and portable export."""
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict,dataclass
import hashlib
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from gutmim.artifacts import REQUIRED_FILES,read_json,sha256,write_json,validate_bundle
from gutmim.configuration import GutMIMConfig
from gutmim.taxonomy import (MODEL_RANKS,REFERENCE_PARSER_FINGERPRINT,TaxonomyPool,TaskVocabulary,
                            parse_corpus_taxonomy,USER_IDENTITY_CONTRACT)
from gutmim.tree_embedding import EdgePathEmbedding,_pair_targets
from gutmim.vocabulary_builder import build_task_vocabulary

def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

@dataclass
class ScratchConfig:
    taxonomy_source: str = "SILVA"
    max_length: int = 512
    clr_epsilon: float = 1e-12
    seed: int = 42
    taxonomy_steps: int = 2000
    taxonomy_batch_size: int = 1024
    taxonomy_learning_rate: float = 1e-3
    taxonomy_eval_interval: int = 100
    taxonomy_patience: int = 3
    taxonomy_min_delta: float = 1e-4
    taxonomy_validation_pairs: int = 2048
    cooccurrence_min_prevalence: int = 2
    cooccurrence_support: float = 1.0
    cooccurrence_svd_iterations: int = 3
    cooccurrence_oversampling: int = 8

    def __post_init__(self):
        if self.taxonomy_source not in {"SILVA","HMC"}:
            raise ValueError("taxonomy_source selects SILVA-style rank syntax or HMC input syntax")
        for name in ("max_length","taxonomy_steps","taxonomy_batch_size","taxonomy_eval_interval","taxonomy_patience","taxonomy_validation_pairs","cooccurrence_min_prevalence"):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,int) or value<1:
                raise ValueError(name+" must be a positive integer")
        for name in ("seed","cooccurrence_svd_iterations","cooccurrence_oversampling"):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,int) or value<0:
                raise ValueError(name+" must be a nonnegative integer")
        for name in ("clr_epsilon","taxonomy_learning_rate","taxonomy_min_delta","cooccurrence_support"):
            value=getattr(self,name)
            if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
                raise ValueError(name+" must be finite and nonnegative")
        if not 0<self.clr_epsilon<1 or self.taxonomy_learning_rate==0:
            raise ValueError("CLR epsilon and taxonomy learning rate must be positive")

def collect_training(abundance,taxonomy,config):
    if not isinstance(abundance,Mapping) or not abundance or not isinstance(taxonomy,Mapping):
        raise ValueError("provide nonempty sample-abundance and feature-taxonomy mappings")
    paths_by_feature,samples={},{}
    for sample,features in abundance.items():
        if not isinstance(sample,str) or not sample or not isinstance(features,Mapping):
            raise ValueError("sample IDs must be nonempty strings with feature mappings")
        grouped={}
        for feature,raw in features.items():
            if not isinstance(feature,str) or not feature or isinstance(raw,bool):
                raise ValueError("feature IDs must be nonempty strings and abundances numeric")
            value=float(raw)
            if not math.isfinite(value) or value<0:
                raise ValueError("abundances must be finite and nonnegative")
            if value==0:
                continue
            if feature not in paths_by_feature:
                if not isinstance(taxonomy.get(feature),str):
                    raise ValueError("every positive training feature needs a taxonomy string")
                parsed=parse_corpus_taxonomy(taxonomy[feature],config.taxonomy_source)
                path=tuple(value for value in parsed if value)
                if not path:
                    raise ValueError("positive features need a nonempty trusted taxonomy prefix")
                paths_by_feature[feature]=path
            path=paths_by_feature[feature]
            grouped[path]=grouped.get(path,0.0)+value
            if not math.isfinite(grouped[path]):
                raise ValueError("summed abundance is not finite")
        if not grouped:
            raise ValueError("every training sample needs a positive feature")
        samples[sample]=grouped
    paths=sorted({path for values in samples.values() for path in values})
    if not any(len(path)==6 for path in paths):
        raise ValueError("training taxonomy needs at least one complete domain-to-genus path; partial prefixes otherwise remain supported")
    return samples,paths

def build_pool(paths,assets):
    prefixes={()}
    for path in paths:
        prefixes.update(path[:depth] for depth in range(1,len(path)+1))
    ordered=[()]+sorted(prefixes-{()},key=lambda value:(len(value),value))
    by_path={path:index for index,path in enumerate(ordered)}
    level_paths={depth:sorted(path for path in ordered if len(path)==depth) for depth in range(1,7)}
    level_ids={path:index for depth in level_paths for index,path in enumerate(level_paths[depth])}
    nodes=[]
    for node_id,path in enumerate(ordered):
        depth=len(path)
        nodes.append({"reference_node_id":node_id,"parent_node_id":by_path[path[:-1]] if depth else 0,
            "depth":depth,"rank":MODEL_RANKS[depth-1] if depth else "ROOT","labels":list(path),"normalized_labels":list(path),
            "path_node_ids":[by_path[path[:d]] for d in range(1,depth+1)],
            "reference_level_ids":[level_ids[path[:d]] if d<=depth else -1 for d in range(1,7)]})
    core={"schema":"gutmim.taxonomy_nodes","ranks":list(MODEL_RANKS),"nodes":nodes,
          "class_counts":[len(level_paths[depth]) for depth in range(1,7)]}
    pool_fingerprint=fingerprint(core)
    write_json(assets/"nodes.json",dict(core,pool_fingerprint=pool_fingerprint))
    manifest={"schema":"gutmim.taxonomy_pool","identity_namespace":"reference","ranks":list(MODEL_RANKS),
        "class_counts":core["class_counts"],"special_tokens":{"PAD":0,"NORMAL":1},"pool_fingerprint":pool_fingerprint,
        "reference":{"kind":"user_training_taxonomy","sha256":fingerprint(paths),"parser_fingerprint":REFERENCE_PARSER_FINGERPRINT},
        "assets":{"nodes":{"path":"nodes.json","sha256":sha256(assets/"nodes.json")},"encoder":{"path":"taxonomy.pt"}}}
    write_json(assets/"pool.json",manifest)
    return TaxonomyPool.load(assets/"pool.json"),by_path

def fit_taxonomy(pool,config):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        model=EdgePathEmbedding(pool,128)
    optimizer=torch.optim.Adam(model.parameters(),lr=config.taxonomy_learning_rate)
    generator=torch.Generator().manual_seed(config.seed)
    validation_generator=torch.Generator().manual_seed(config.seed+1)
    depths=torch.tensor([node["depth"] for node in pool.nodes],dtype=torch.long)
    val_left=torch.randint(pool.node_count,(config.taxonomy_validation_pairs,),generator=validation_generator)
    val_right=torch.randint(pool.node_count,(config.taxonomy_validation_pairs,),generator=validation_generator)
    val_target=_pair_targets(model.path_node_ids,depths,val_left,val_right)
    best_error=float("inf");best_table=None;best_step=0;stale=0
    for step in range(1,config.taxonomy_steps+1):
        left=torch.randint(pool.node_count,(config.taxonomy_batch_size,),generator=generator)
        right=torch.randint(pool.node_count,(config.taxonomy_batch_size,),generator=generator)
        table=model.node_embeddings()
        target=_pair_targets(model.path_node_ids,depths,left,right)
        distance=(table[left]-table[right]).square().sum(-1)
        loss=F.huber_loss((distance-target)/(1+target),torch.zeros_like(target),delta=1.0)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError("taxonomy prior loss is not finite")
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if step==1 or step%config.taxonomy_eval_interval==0 or step==config.taxonomy_steps:
            with torch.no_grad():
                current=model.node_embeddings()
                distance=(current[val_left]-current[val_right]).square().sum(-1)
                error=float(((distance-val_target)/(1+val_target)).abs().mean())
            if error<best_error-config.taxonomy_min_delta:
                best_error,best_step,best_table,stale=error,step,current.detach().clone(),0
            else:
                stale+=1
            if stale>=config.taxonomy_patience:
                break
    if best_table is None or not bool(torch.isfinite(best_table).all()):
        raise FloatingPointError("taxonomy prior has no finite fitted table")
    best_table[0].zero_()
    return best_table,{"steps":step,"best_step":best_step,"normalized_tree_distance_mae":best_error,
                       "internal_validation_pairs":config.taxonomy_validation_pairs}

def fit_cooccurrence(samples,config):
    prevalence=Counter(key for values in samples.values() for key in values)
    keys=sorted(key for key,count in prevalence.items() if count>=config.cooccurrence_min_prevalence)
    positions={key:index for index,key in enumerate(keys)}
    rows,columns=[],[]
    for index,sample in enumerate(sorted(samples)):
        for key in sorted(samples[sample]):
            if key in positions:
                rows.append(index);columns.append(positions[key])
    count=len(keys)
    table=torch.zeros(count+1,128)
    available=torch.zeros(count+1,dtype=torch.bool)
    nnz=0;rank=0
    if count>1:
        indices=torch.tensor([rows,columns],dtype=torch.long)
        presence=torch.sparse_coo_tensor(indices,torch.ones(len(rows),dtype=torch.float64),(len(samples),count)).coalesce()
        co=torch.sparse.mm(presence.transpose(0,1).coalesce(),presence).coalesce()
        coordinates=co.indices();values=co.values()
        valid=(coordinates[0]!=coordinates[1]) & values.ge(config.cooccurrence_support)
        coordinates,values=coordinates[:,valid],values[valid]
        marginal=torch.tensor([prevalence[key] for key in keys],dtype=torch.float64)
        ppmi=(len(samples)*values/(marginal[coordinates[0]]*marginal[coordinates[1]])).log().clamp_min(0)
        valid=ppmi.gt(0);coordinates,ppmi=coordinates[:,valid],ppmi[valid]
        matrix=torch.sparse_coo_tensor(coordinates,ppmi,(count,count)).coalesce()
        nnz=matrix._nnz()
        if nnz:
            rank=min(128,count-1)
            q=min(count,rank+config.cooccurrence_oversampling)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(config.seed)
                u,singular,_v=torch.svd_lowrank(matrix,q=q,niter=config.cooccurrence_svd_iterations)
            order=singular.argsort(descending=True)[:rank]
            embedding=u[:,order]*singular[order].clamp_min(0).sqrt()
            pivots=embedding.abs().argmax(0)
            signs=embedding[pivots,torch.arange(rank)].sign()
            embedding*=torch.where(signs==0,torch.ones_like(signs),signs)
            table[1:,:rank]=embedding.float()
            available[1+torch.unique(coordinates[0])]=True
    if not bool(torch.isfinite(table).all()):
        raise FloatingPointError("co-occurrence embeddings are not finite")
    return keys,table,available,{"train_sample_count":len(samples),"vocabulary_size":count,"ppmi_edges":nnz,
                               "svd_rank":rank,"available_taxa":int(available.sum()),"uses_untruncated_train_presence":True}

def build_scratch_bundle(*,abundance,taxonomy,output_dir,config=None,model_kwargs=None):
    from gutmim.modeling import GutMIMModel
    config=config or ScratchConfig()
    if not isinstance(config,ScratchConfig):
        raise TypeError("config must be ScratchConfig")
    samples,paths=collect_training(abundance,taxonomy,config)
    output=Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError("scratch bundle destination must not already exist")
    model_kwargs=dict(model_kwargs or {})
    if set(model_kwargs)&{"data_task_class_counts","max_len"}:
        raise ValueError("class counts are derived from train data; sequence length belongs in ScratchConfig")
    output.mkdir(parents=True);assets=output/"assets";assets.mkdir()
    pool,by_path=build_pool(paths,assets)
    identities=[{"data_taxon_key":"reference:"+str(by_path[path]),"confirmed_reference_node_id":by_path[path],"source_ids":[]} for path in paths]
    build_task_vocabulary(identities,identities,assets/"vocabulary.json",pool=pool)
    vocabulary=TaskVocabulary.load(assets/"vocabulary.json")
    cfg=GutMIMConfig(data_task_class_counts=vocabulary.class_counts,max_len=config.max_length,**model_kwargs)
    taxonomy_table,taxonomy_report=fit_taxonomy(pool,config)
    torch.save({"schema":"gutmim.taxonomy_encoder","pool_fingerprint":pool.pool_fingerprint,
        "reference_sha256":pool.reference_sha256,"parser_fingerprint":pool.parser_fingerprint,"node_embeddings":taxonomy_table},assets/"taxonomy.pt")
    canonical={sample:{"reference:"+str(by_path[path]):value for path,value in values.items()} for sample,values in samples.items()}
    keys,co_table,available,co_report=fit_cooccurrence(canonical,config)
    corpus_hash=fingerprint([[sample,sorted(values.items())] for sample,values in sorted(canonical.items())])
    vocabulary_hash=fingerprint(keys)
    torch.save({"schema":"gutmim.cooccurrence_encoder","identity_contract":USER_IDENTITY_CONTRACT,
        "pool_fingerprint":pool.pool_fingerprint,"reference_sha256":pool.reference_sha256,"parser_fingerprint":pool.parser_fingerprint,
        "data_taxon_keys":keys,"cooccurrence_ids":list(range(len(keys)+1)),"embeddings":co_table,"available":available,
        "corpus_fingerprint":corpus_hash,"vocabulary_fingerprint":vocabulary_hash},assets/"cooccurrence.pt")
    write_json(output/"config.json",asdict(cfg))
    write_json(output/"processing.json",{"max_length":config.max_length,"clr_epsilon":config.clr_epsilon,
               "taxonomy_source":config.taxonomy_source,"aliases":{}})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        model=GutMIMModel(cfg,pool_manifest=str(assets/"pool.json"),taxonomy_asset=str(assets/"taxonomy.pt"),
                         data_task_vocabulary=str(assets/"vocabulary.json"),cooccurrence_asset=str(assets/"cooccurrence.pt"))
    torch.save({key:value.detach().cpu().clone() for key,value in model.state_dict().items()},output/"model.pt")
    write_json(output/"manifest.json",{"schema":"gutmim.inference_bundle",
               "files":{name:sha256(output/name) for name in sorted(REQUIRED_FILES)}})
    validate_bundle(output)
    report={"schema":"gutmim.scratch_asset_build","identity_namespace":"reference","build_config":asdict(config),
            "train_sample_count":len(samples),"train_identity_count":len(paths),"taxonomy_node_count":pool.node_count,
            "taxonomy_prior":taxonomy_report,"cooccurrence_prior":co_report,"train_corpus_fingerprint":corpus_hash,
            "main_model_initialization":"random","pretrained_assets_used":False}
    write_json(output/"asset_build.json",report)
    return output

@dataclass
class ScratchPretrainingResult:
    model: object
    processor: object
    model_dir: Path
    history: dict
    asset_report: dict

def pretrain_from_scratch(*,train_abundance,taxonomy,output_dir,validation_abundance=None,validation_taxonomy=None,
                          scratch_config=None,training_config=None,model_kwargs=None):
    from gutmim.datasets import GutMIMDataset
    from gutmim.modeling import GutMIMModel
    from gutmim.processing import GutMIMProcessor
    from gutmim.pretraining import GutMIMPretrainer,PretrainingConfig
    config=scratch_config or ScratchConfig()
    training=training_config or PretrainingConfig()
    if not isinstance(config,ScratchConfig) or not isinstance(training,PretrainingConfig):
        raise TypeError("provide ScratchConfig and PretrainingConfig")
    if not isinstance(train_abundance,Mapping):
        raise ValueError("train_abundance must map sample IDs to feature mappings")
    if validation_abundance is not None:
        if not isinstance(validation_abundance,Mapping) or not validation_abundance:
            raise ValueError("validation_abundance must be a nonempty sample mapping")
        if set(train_abundance)&set(validation_abundance):
            raise ValueError("training and validation sample IDs must be disjoint")
    elif validation_taxonomy is not None:
        raise ValueError("validation_taxonomy requires validation_abundance")
    if training.patience is not None and validation_abundance is None:
        raise ValueError("early stopping requires validation data")
    output=Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError("scratch training destination must not already exist")
    initial=build_scratch_bundle(abundance=train_abundance,taxonomy=taxonomy,output_dir=output/"initialization",config=config,model_kwargs=model_kwargs)
    model=GutMIMModel.from_pretrained(initial)
    processor=GutMIMProcessor.from_pretrained(initial)
    train=GutMIMDataset(processor,abundance=train_abundance,taxonomy=taxonomy)
    validation=None if validation_abundance is None else GutMIMDataset(processor,abundance=validation_abundance,
        taxonomy=taxonomy if validation_taxonomy is None else validation_taxonomy)
    history=GutMIMPretrainer(model,training).fit(train,validation_data=validation,output_dir=output/"training")
    final=output/"training/model"
    final_processor=GutMIMProcessor.from_pretrained(final)
    model._bundle_root=final
    report=read_json(initial/"asset_build.json")
    write_json(output/"asset_build.json",report)
    return ScratchPretrainingResult(model,final_processor,final,history,report)
