# GutMIM

A Python interface for gut microbiome representations and community reconstruction.
The package provides the established gated-fusion Performer model, frozen-prior input
processing, strict portable model loading, token representations, explicit mean pooling,
and masked taxonomy/abundance reconstruction.

## Install

Use Python with PyTorch support for your target compute environment, then install from the repository:

```bash
python -m pip install .
```

Model weights, frozen priors, raw datasets, training checkpoints, and private site settings
are distributed separately. This repository does not download or select a model automatically.
A working inference session requires a complete local model bundle.

## Python usage

```python
import torch
from gutmim import GutMIMModel, GutMIMProcessor

processor = GutMIMProcessor.from_pretrained("artifacts/model")
model = GutMIMModel.from_pretrained("artifacts/model", device="cpu")
batch = processor(
    abundance={"sample_a": {"feature_a": 3.0, "feature_b": 1.0}},
    taxonomy={
        "feature_a": "d__Bacteria;p__Firmicutes;c__Clostridia;o__Eubacteriales;f__Lachnospiraceae;g__Blautia",
        "feature_b": "d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Bacteroidaceae;g__Bacteroides",
    },
)
with torch.inference_mode():
    output = model(**batch.model_inputs)
    token_embeddings = output["hidden_states"]
    sample_embeddings = model.encode(batch.model_inputs, pooling="mean")
```

`GutMIMBatch` keeps sample IDs, canonical token keys, and resolution audit records outside
model inputs. `batch.to(device)` moves its tensors. Pooling is always explicit.
Input taxonomy uses six ranks, from domain through genus; species annotations are ignored.
Repeated canonical identities are summed, positive identities are selected by abundance
with canonical-key tie breaking, retained tokens are sorted by key, and CLR is applied once.
Frozen priors are never refitted on inference samples. Unseen identities use zero residual IDs
and unavailable co-occurrence entries while retaining resolved reference-prior information.

## Reconstruction

```python
mask = torch.zeros_like(batch.model_inputs["input_mask"])
mask[0, 0] = True
reconstruction = model.reconstruct(
    batch.model_inputs, abundance_mask=mask, taxonomy_mask=mask, top_k=5
)
```

`abundance_clr` contains predictions in CLR space for selected positions, not raw abundance.
Taxonomy output contains task-node paths, path depths, and log scores. The vocabulary in
the model bundle maps task nodes to biological labels. Taxonomy reconstruction masks both
taxonomy and co-occurrence branches to prevent the target identity leaking through a prior.

## Command line

```bash
gutmim --model artifacts/model --abundance abundance.json --taxonomy taxonomy.json --pooling mean --output embeddings.json
```

JSON input uses the same mappings as the Python example. Output files are not overwritten.

## Model export and validation

See [model bundle documentation](docs/model_bundle.md) for explicitly supplied source assets,
compute-node export, and relocation/save-load validation. Export settings stay outside this
repository. The source checkpoint is never modified.

The initial publication has been checked for Python and shell syntax and private-path leaks.
Runtime tests and real-checkpoint export must be run on a compute node before treating the
distribution as a validated model release. No numerical equivalence claim is made yet.
