"""Train GutMIM using explicit data paths and typed command-line parameters."""
import argparse
import dataclasses
import json
from pathlib import Path
from gutmim.artifacts import read_json

def _fields(parser, cls, *, exclude=(), prefix='', dest_prefix='', optional=False):
    """Use the public dataclass defaults as the single source of CLI defaults."""
    none_types={'gradient_clip':float,'max_steps':int,'patience':int}
    for field in dataclasses.fields(cls):
        if field.name in exclude or field.default is dataclasses.MISSING:
            continue
        value=field.default
        kind=type(value) if value is not None else none_types.get(field.name,str)
        flag='--'+prefix+field.name.replace('_','-')
        dest=dest_prefix+field.name
        parser.add_argument(flag,dest=dest,type=kind,default=None if optional else value,
                            help=field.name.replace('_',' ')+' (default: '+str(value)+')')

def build_parser():
    from gutmim import TrainingConfig,PretrainingConfig,GutMIMConfig
    from gutmim.scratch import ScratchConfig
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='mode',required=True)
    for mode in ['from-scratch','pretrain','classification','regression']:
        command=commands.add_parser(mode)
        command.add_argument('--train-abundance',type=Path,required=True)
        command.add_argument('--train-taxonomy',type=Path,required=True)
        command.add_argument('--validation-abundance',type=Path)
        command.add_argument('--validation-taxonomy',type=Path)
        command.add_argument('--output',type=Path,required=True)
        command.add_argument('--max-length',type=int,default=512 if mode=='from-scratch' else None)
        training=PretrainingConfig if mode in ['from-scratch','pretrain'] else TrainingConfig
        _fields(command.add_argument_group('Training'),training)
        command.add_argument('--no-gradient-clip',dest='gradient_clip',action='store_const',const=None,default=argparse.SUPPRESS)
        if mode!='from-scratch':
            command.add_argument('--model',type=Path,required=True)
        if mode=='from-scratch':
            group=command.add_argument_group('Priors built from training data')
            _fields(group,ScratchConfig,exclude={'seed','max_length'})
            group.add_argument('--prior-seed',type=int,help='Prior seed; defaults to --seed')
        if mode in ['from-scratch','pretrain']:
            if mode=='pretrain':command.add_argument('--initialization',choices=['pretrained','random'],default='pretrained')
            _fields(command.add_argument_group('Random backbone architecture'),GutMIMConfig,
                    exclude={'data_task_class_counts','max_len'},dest_prefix='model_',optional=True)
            command.add_argument('--model-max-length',type=int,dest='model_max_len')
        else:
            command.add_argument('--train-labels',type=Path,required=True)
            command.add_argument('--validation-labels',type=Path)
            group=command.add_argument_group('Prediction head')
            group.add_argument('--pooling',choices=['mean','max'],default='mean')
            group.add_argument('--head-hidden-dim',type=int)
            group.add_argument('--head-dropout',type=float,default=0.1)
            group.add_argument('--head-seed',type=int)
            group.add_argument('--freeze-backbone',action=argparse.BooleanOptionalAction,default=False)
            if mode=='classification':
                group.add_argument('--num-classes',type=int,required=True)
                group.add_argument('--multilabel',action='store_true')
                group.add_argument('--class-weights',type=float,nargs='+')
                group.add_argument('--positive-weights',type=float,nargs='+')
            else:
                group.add_argument('--num-targets',type=int,default=1)
                group.add_argument('--regression-loss',choices=['mse','huber'],default='mse')
                group.add_argument('--huber-delta',type=float,default=1.0)
    return parser

def run(args):
    from gutmim import (GutMIMDataset,GutMIMModel,GutMIMProcessor,GutMIMConfig,
                        GutMIMForClassification,GutMIMForRegression,GutMIMTrainer,
                        TrainingConfig,GutMIMPretrainer,PretrainingConfig)
    def path(value):return value.expanduser().resolve()
    pretraining=args.mode in ['from-scratch','pretrain']
    training_type=PretrainingConfig if pretraining else TrainingConfig
    settings=training_type(**{f.name:getattr(args,f.name) for f in dataclasses.fields(training_type)})
    validation_fields=[args.validation_abundance,args.validation_taxonomy]
    if not pretraining:validation_fields.append(args.validation_labels)
    if any(v is not None for v in validation_fields) and any(v is None for v in validation_fields):
        raise ValueError('provide every validation data path or omit all validation paths')
    overrides={f.name:getattr(args,'model_'+f.name) for f in dataclasses.fields(GutMIMConfig)
               if hasattr(args,'model_'+f.name) and getattr(args,'model_'+f.name) is not None}
    if args.mode=='pretrain' and args.initialization=='pretrained' and overrides:
        raise ValueError('backbone architecture flags require --initialization random or from-scratch')
    train_abundance=read_json(path(args.train_abundance))
    train_taxonomy=read_json(path(args.train_taxonomy))
    validation_abundance=None if args.validation_abundance is None else read_json(path(args.validation_abundance))
    validation_taxonomy=None if args.validation_taxonomy is None else read_json(path(args.validation_taxonomy))
    if args.mode=='from-scratch':
        from gutmim.scratch import ScratchConfig,pretrain_from_scratch
        values={f.name:getattr(args,f.name) for f in dataclasses.fields(ScratchConfig) if f.name not in ['seed','max_length']}
        values.update(seed=args.seed if args.prior_seed is None else args.prior_seed,max_length=args.max_length)
        result=pretrain_from_scratch(train_abundance=train_abundance,taxonomy=train_taxonomy,
            validation_abundance=validation_abundance,validation_taxonomy=validation_taxonomy,
            output_dir=path(args.output),scratch_config=ScratchConfig(**values),
            training_config=settings,model_kwargs=overrides)
        return {'history':result.history,'asset_build':result.asset_report}
    model_dir=path(args.model)
    processor=GutMIMProcessor.from_pretrained(model_dir,max_length=args.max_length)
    train=GutMIMDataset(processor,abundance=train_abundance,taxonomy=train_taxonomy,
        labels=None if pretraining else read_json(path(args.train_labels)))
    validation=None if validation_abundance is None else GutMIMDataset(processor,
        abundance=validation_abundance,taxonomy=validation_taxonomy,
        labels=None if pretraining else read_json(path(args.validation_labels)))
    if args.mode=='pretrain':
        if args.initialization=='pretrained':model=GutMIMModel.from_pretrained(model_dir)
        else:
            values=read_json(model_dir/'config.json');values.update(overrides)
            model=GutMIMModel.from_assets(model_dir,config=GutMIMConfig(**values),seed=settings.seed)
        trainer=GutMIMPretrainer(model,settings)
    else:
        head=dict(pooling=args.pooling,head_hidden_dim=args.head_hidden_dim,head_dropout=args.head_dropout,
                  freeze_backbone=args.freeze_backbone,seed=args.seed if args.head_seed is None else args.head_seed)
        if args.mode=='classification':
            model=GutMIMForClassification.from_pretrained(model_dir,num_classes=args.num_classes,multilabel=args.multilabel,**head)
            trainer=GutMIMTrainer(model,settings,class_weights=args.class_weights,positive_weights=args.positive_weights)
        else:
            model=GutMIMForRegression.from_pretrained(model_dir,num_targets=args.num_targets,**head)
            trainer=GutMIMTrainer(model,settings,regression_loss=args.regression_loss,huber_delta=args.huber_delta)
    return trainer.fit(train,validation_data=validation,output_dir=path(args.output))

def main(argv=None):
    result=run(build_parser().parse_args(argv))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
