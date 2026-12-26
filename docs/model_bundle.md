# Portable model bundle

```text
model/
├── manifest.json
├── config.json
├── processing.json
├── model.pt
└── assets/
    ├── pool.json
    ├── nodes.json
    ├── vocabulary.json
    ├── taxonomy.pt
    └── cooccurrence.pt
```

All internal asset paths are relative to their manifest directory. The outer manifest
records content hashes for the complete required file set. The raw reference text and
training corpus are needed only during export for provenance verification. They are not
runtime dependencies. The bundle contains tensor weights and frozen identity/prior data;
it omits optimizer state, training sample IDs, historical paths, and training logs.

## Export

Install the package, then export using explicit paths from the repository root:

```bash
python tools/export_model.py \
  --checkpoint checkpoint.pt --pool pool_manifest.json \
  --nodes reference_nodes.json --reference reference_lineages.txt \
  --vocabulary task_vocabulary.json --taxonomy-asset taxonomy_prior.pt \
  --cooccurrence-asset cooccurrence_prior.pt --cooccurrence-corpus corpus_manifest.json \
  --output portable_model --taxonomy-source SILVA
```

Paths are resolved from the current working directory. The output directory must be new.
Supply a trusted training checkpoint. Export verifies source asset hashes, removes source-path
metadata, checks the portable pool and vocabulary, and strictly loads model weights.
Bundle JSON files describe model structure, identity assets, preprocessing, and content hashes;
they are required for model loading and are not user-written run configurations.

## Validation

```bash
python -m unittest discover -s tests
python tools/validate_model.py --model pretrained/gutmim --report inference_check.json
```

The validation checks strict model loading, PAD isolation,
finite masked reconstruction, and save/load after relocation. It requires a SILVA-configured
bundle. A production release also requires comparison against the trusted source model on
the same canonical inputs. Do not infer that newly generated artifacts have been validated
merely because the source files compile.

## Scope

The package exposes representations, reconstruction, pretraining, and supervised task heads.
Disease prediction requires a separately trained task head. Cohort-specific experiments and
plotting are maintained in GutMIM-paper. Raw datasets and training checkpoint histories are
not included in the model bundle.

## Published checkpoint

The complete pretrained inference bundle is in `pretrained/gutmim/`; use Git LFS to retrieve
its large assets.
Synthetic contract tests run with `python -m unittest discover -s tests -v`.
To compare against a trusted source checkpoint, supply the source implementation and its assets:

```bash
python tools/validate_model.py --model pretrained/gutmim \
  --source-root source_code --source-checkpoint checkpoint.pt \
  --source-pool pool_manifest.json --source-taxonomy taxonomy_prior.pt \
  --source-vocabulary task_vocabulary.json --source-cooccurrence cooccurrence_prior.pt \
  --source-corpus corpus_manifest.json
```

The comparison checks hidden states, abundance predictions, and fusion gate weights on identical canonical inputs.
