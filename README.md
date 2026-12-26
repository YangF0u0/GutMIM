# GutMIM

The cohort-specific disease classification, transfer, PRISM, COCOA, Gut15, GutBugs and keystoneness workflows are maintained in [GutMIM-paper](https://github.com/YangF0u0/GutMIM-paper). They use this package and the public pretrained bundle.

GutMIM provides representation extraction, masked reconstruction, pretraining on user data, and general classification and regression fine-tuning for gut microbiome data. This repository includes pretrained weights and frozen priors.

## Installation and model weights

Install Python, Git, and Git LFS, clone this repository, and run the following commands from its root directory:

```bash
git lfs install
git lfs pull
python -m pip install .
```

The bundled weights correspond to the manuscript checkpoint selected at optimization step 64,000.
The complete model bundle is available in [`pretrained/gutmim/`](pretrained/gutmim/). Large files are managed with Git LFS.
Model loading requires all files in that directory; downloading only `model.pt` is insufficient.
Inference does not automatically select a model, download training data, or refit priors.

## Extract representations

Provide two dictionaries: a mapping from samples to nonnegative feature abundances, and a mapping from features to taxonomy strings.
Taxonomy uses six ranks from domain to genus; species annotations are excluded from model inputs.

```python
import torch
from gutmim import GutMIMModel, GutMIMProcessor

model_dir = "pretrained/gutmim"
processor = GutMIMProcessor.from_pretrained(model_dir)
model = GutMIMModel.from_pretrained(model_dir, device="cpu")

batch = processor(
    abundance={"sample_a": {"feature_a": 3.0, "feature_b": 1.0}},
    taxonomy={
        "feature_a": "d__Bacteria;p__Firmicutes;c__Clostridia;o__Eubacteriales;f__Lachnospiraceae;g__Blautia",
        "feature_b": "d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Bacteroidaceae;g__Bacteroides",
    },
)
with torch.inference_mode():
    token_output = model.encode(batch.model_inputs)
    sample_embeddings = model.encode(batch.model_inputs, pooling="mean")

print(token_output["hidden_states"].shape)  # Samples, sequence length, embedding dimension
print(sample_embeddings.shape)             # Samples, embedding dimension
```

`batch.sample_ids` and `batch.token_keys` identify the corresponding outputs; `batch.audit` records taxonomy resolution.
For GPU inference, load the model with `device="cuda"` and move the batch with `batch = batch.to("cuda")`.
Sample-level pooling requires an explicit `pooling="mean"`; padding tokens are excluded.

## Masked reconstruction

```python
mask = torch.zeros_like(batch.model_inputs["input_mask"])
mask[0, 0] = True
reconstruction = model.reconstruct(
    batch.model_inputs,
    abundance_mask=mask,
    taxonomy_mask=mask,
    top_k=5,
)
print(reconstruction["abundance_clr"])
print(reconstruction["taxonomy_paths"])
```

Abundance masking recenters the visible tokens before inference and restores that reference in the returned CLR predictions. At least one real token must remain visible in each masked sample. Predictions are in CLR space rather than raw abundance units. Taxonomy outputs contain task-tree node paths, trusted depths, and log scores.
Node mappings are available in `assets/vocabulary.json` within the model bundle. Disease prediction additionally requires a trained task head.

## Command line

Save the two input dictionaries as JSON files, then run:

```bash
gutmim --model pretrained/gutmim --abundance abundance.json --taxonomy taxonomy.json --pooling mean --output embeddings.json
```

Existing output files are not overwritten.

## Pretrain from scratch

`pretrain_from_scratch(...)` builds a reference tree, vocabulary, taxonomy prior, and co-occurrence prior from user-provided training abundances and taxonomy, then pretrains a randomly initialized backbone. No existing model download is required.
Validation data are used only for evaluation and model selection, never for asset construction.

```python
from gutmim import pretrain_from_scratch, ScratchConfig, PretrainingConfig
result = pretrain_from_scratch(
    train_abundance=train_abundance, taxonomy=taxonomy,
    validation_abundance=validation_abundance,
    output_dir="artifacts/scratch_training",
    scratch_config=ScratchConfig(taxonomy_steps=2000),
    training_config=PretrainingConfig(epochs=3, batch_size=8),
)
```

For training from scratch only, install the source package without downloading the published weights.
See the [pretraining from scratch guide](docs/from_scratch.md) for parameters, outputs, and data requirements.
```bash
gutmim-train from-scratch \
  --train-abundance inputs/train_abundance.json --train-taxonomy inputs/taxonomy.json \
  --output artifacts/scratch_training --epochs 3 --batch-size 8 \
  --taxonomy-steps 2000 --device cpu
```

## Pretraining on user data and downstream fine-tuning

Create a dataset from user-provided abundances, taxonomy, and optional labels:

```python
from gutmim import GutMIMDataset
train_data = GutMIMDataset(processor, abundance=train_abundance, taxonomy=taxonomy)
```

Continue pretraining with `GutMIMPretrainer(model, PretrainingConfig(...)).fit(train_data)`.
Alternatively, initialize the backbone randomly with `GutMIMModel.from_assets(model_dir, seed=42)` before training; the priors and vocabulary remain frozen.

For downstream tasks, use `GutMIMForClassification.from_pretrained(model_dir, num_classes=2)` or
`GutMIMForRegression.from_pretrained(model_dir, num_targets=1)`, and train with a labeled `GutMIMDataset` and `GutMIMTrainer`.
Supported tasks include binary, multiclass, and multilabel classification, plus single-target and multi-target regression.

Options include epochs, batch size, learning rate, weight decay, device, random seed, masking ratios, loss weights,
class or target counts, task-head architecture, dropout, and backbone freezing. Validation data must be supplied explicitly.

See the [training interface guide](docs/training.md) for complete examples and parameters.
```bash
gutmim-train classification --model pretrained/gutmim \
  --train-abundance inputs/train_abundance.json --train-taxonomy inputs/taxonomy.json \
  --train-labels inputs/train_labels.json --num-classes 2 \
  --output artifacts/classifier --epochs 3 --batch-size 8 --learning-rate 0.00001

gutmim-train pretrain --model pretrained/gutmim \
  --train-abundance inputs/train_abundance.json --train-taxonomy inputs/taxonomy.json \
  --output artifacts/pretraining --initialization pretrained \
  --epochs 3 --batch-size 8 --taxonomy-mask-ratio 0.15 --abundance-mask-ratio 0.15

gutmim-train regression --model pretrained/gutmim \
  --train-abundance inputs/train_abundance.json --train-taxonomy inputs/taxonomy.json \
  --train-labels inputs/train_targets.json --num-targets 1 \
  --output artifacts/regressor --regression-loss huber --huber-delta 1.0
```

Supply your own abundance, taxonomy, and label data files. Paths are relative to the current working directory.
Use `gutmim-train <command> --help` for available parameters. Add `--multilabel` for multilabel classification,
`--freeze-backbone` to train only the task head, or `--initialization random` to pretrain a new backbone with existing priors.
Validation uses `--validation-abundance`, `--validation-taxonomy`, and, for supervised tasks, `--validation-labels`; provide the complete set together.

## Keystoneness mode

Use `GutMIMKeystoneness` to compute model-based K scores for each sample, rank candidates, and allocate contributions across the taxonomy, co-occurrence, and abundance branches.

```python
from gutmim import GutMIMKeystoneness
analyzer = GutMIMKeystoneness.from_pretrained("pretrained/gutmim", batch_size=4)
result = analyzer.score(abundance=abundance, taxonomy=taxonomy)
top_candidates = result.aggregate(rank="genus").rank(top_k=20)
result.save("keystoneness.json")
```

Command line: `gutmim --mode keystoneness --model pretrained/gutmim --abundance abundance.json --taxonomy taxonomy.json --output keystoneness.json`.
K scores sum to one within each sample. Branch contributions satisfy `C = K × gate` and sum to K.
K supports candidate identification within the model; ecological causal interpretations require further validation.
See the [Keystoneness guide](docs/keystoneness.md) for parameters, decomposition definitions, and aggregation rules.

## Validation

Validation covered package installation, synthetic input-contract tests, strict loading of pretrained weights, representation extraction,
padding isolation, masked reconstruction, saving and reloading a relocated model bundle, and output agreement between the exported model and the original pretrained model.

These checks used synthetic abundances and taxonomy identities from the frozen training vocabulary to verify inference and model export.
They do not establish disease-prediction or biological performance on an independent test set.
The model bundle excludes optimizer state, training samples, server paths, and private configuration.

For exporting a model or repeating validation, see the [model bundle guide](docs/model_bundle.md).
