"""Check explicit CLI arguments and dispatch without training or loading weights."""
import contextlib
import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import gutmim
from gutmim import scratch
from gutmim.train_cli import build_parser, run

class ParameterTests(unittest.TestCase):
    def parse(self, mode, *extra):
        values=[mode,'--train-abundance','train.json','--train-taxonomy','taxonomy.json','--output','result']
        if mode!='from-scratch':values += ['--model','model']
        if mode in ('classification','regression'):values += ['--train-labels','labels.json']
        if mode=='classification':values += ['--num-classes','3']
        return build_parser().parse_args([*values,*extra])

    def dispatch(self, args):
        stack=contextlib.ExitStack();self.addCleanup(stack.close)
        names=('GutMIMDataset','GutMIMProcessor','GutMIMModel','GutMIMForClassification',
               'GutMIMForRegression','GutMIMTrainer','GutMIMPretrainer')
        mocks={name:stack.enter_context(patch.object(gutmim,name)) for name in names}
        stack.enter_context(patch('gutmim.train_cli.read_json',return_value={}))
        run(args)
        return mocks

    def test_training_defaults(self):
        for mode in ('from-scratch','pretrain','classification','regression'):
            with self.subTest(mode=mode):
                args=self.parse(mode)
                cls=gutmim.PretrainingConfig if mode in ('from-scratch','pretrain') else gutmim.TrainingConfig
                for field in dataclasses.fields(cls):self.assertEqual(getattr(args,field.name),field.default)
                self.assertFalse(hasattr(args,'config'))

    def test_classification_head_and_optimizer(self):
        args=self.parse('classification','--epochs','7','--batch-size','5','--learning-rate','0.002',
                        '--freeze-backbone','--multilabel','--head-hidden-dim','12','--head-dropout','0.25',
                        '--positive-weights','1','2','3','--no-gradient-clip')
        mocks=self.dispatch(args)
        head=mocks['GutMIMForClassification'].from_pretrained.call_args.kwargs
        self.assertTrue(head['freeze_backbone']);self.assertTrue(head['multilabel'])
        self.assertEqual(head['head_hidden_dim'],12);self.assertEqual(head['head_dropout'],0.25)
        settings=mocks['GutMIMTrainer'].call_args.args[1]
        self.assertEqual((settings.epochs,settings.batch_size,settings.learning_rate),(7,5,0.002))
        self.assertIsNone(settings.gradient_clip)
        self.assertEqual(mocks['GutMIMTrainer'].call_args.kwargs['positive_weights'],[1,2,3])

    def test_regression_objective(self):
        mocks=self.dispatch(self.parse('regression','--num-targets','4','--regression-loss','huber','--huber-delta','0.5'))
        self.assertEqual(mocks['GutMIMForRegression'].from_pretrained.call_args.kwargs['num_targets'],4)
        self.assertEqual(mocks['GutMIMTrainer'].call_args.kwargs,dict(regression_loss='huber',huber_delta=0.5))

    def test_pretrained_and_random_initialization(self):
        mocks=self.dispatch(self.parse('pretrain','--taxonomy-mask-ratio','0.25','--abundance-loss-weight','2'))
        mocks['GutMIMModel'].from_pretrained.assert_called_once()
        settings=mocks['GutMIMPretrainer'].call_args.args[1]
        self.assertEqual(settings.taxonomy_mask_ratio,0.25);self.assertEqual(settings.abundance_loss_weight,2)
        model_cfg=dataclasses.asdict(gutmim.GutMIMConfig(data_task_class_counts=(2,2,2,2,2,2)))
        args=self.parse('pretrain','--initialization','random','--d-model','24','--num-heads','4')
        with contextlib.ExitStack() as stack:
            names=('GutMIMDataset','GutMIMProcessor','GutMIMModel','GutMIMPretrainer')
            m={n:stack.enter_context(patch.object(gutmim,n)) for n in names}
            stack.enter_context(patch('gutmim.train_cli.read_json',return_value=model_cfg))
            run(args)
            self.assertEqual(m['GutMIMModel'].from_assets.call_args.kwargs['config'].d_model,24)
            m['GutMIMModel'].from_pretrained.assert_not_called()

    def test_scratch_prior_and_backbone_parameters(self):
        args=self.parse('from-scratch','--seed','7','--prior-seed','9','--taxonomy-steps','3',
                        '--d-model','24','--num-heads','4','--model-max-length','16')
        result=SimpleNamespace(history=[],asset_report={})
        with patch('gutmim.train_cli.read_json',return_value={}),patch.object(scratch,'pretrain_from_scratch',return_value=result) as train:
            run(args)
        values=train.call_args.kwargs
        self.assertEqual(values['scratch_config'].seed,9)
        self.assertEqual(values['scratch_config'].taxonomy_steps,3)
        self.assertEqual(values['training_config'].seed,7)
        self.assertEqual(values['model_kwargs'],dict(d_model=24,num_heads=4,max_len=16))

    def test_validation_paths_are_atomic(self):
        for mode in ('from-scratch','pretrain','classification','regression'):
            with self.subTest(mode=mode),patch('gutmim.train_cli.read_json') as read:
                with self.assertRaisesRegex(ValueError,'validation data path'):
                    run(self.parse(mode,'--validation-abundance','validation.json'))
                read.assert_not_called()

    def test_validation_paths_reach_dataset(self):
        mocks=self.dispatch(self.parse('classification','--validation-abundance','validation.json',
                                      '--validation-taxonomy','taxonomy.json','--validation-labels','labels.json'))
        self.assertEqual(mocks['GutMIMDataset'].call_count,2)
        self.assertIsNotNone(mocks['GutMIMTrainer'].return_value.fit.call_args.kwargs['validation_data'])

    def test_architecture_overrides_require_random_initialization(self):
        with self.assertRaisesRegex(ValueError,'architecture flags'),patch('gutmim.train_cli.read_json') as read:
            run(self.parse('pretrain','--d-model','24'))
        read.assert_not_called()

if __name__=='__main__':unittest.main()
