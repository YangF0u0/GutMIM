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

Install the package in the prepared compute environment. Create a private JSON settings
file outside the repository containing these explicit arguments:

```json
{
  "checkpoint": "checkpoint.pt",
  "pool": "pool_manifest.json",
  "nodes": "reference_nodes.json",
  "reference": "reference_lineages.txt",
  "vocabulary": "task_vocabulary.json",
  "taxonomy_asset": "taxonomy_prior.pt",
  "cooccurrence_asset": "cooccurrence_prior.pt",
  "cooccurrence_corpus": "corpus_manifest.json",
  "output": "portable_model",
  "taxonomy_source": "SILVA"
}
```

Source paths are interpreted from the Slurm submission directory. The output must be new.
Supply only a trusted training checkpoint: export reads its training serialization format.
Public inference loads tensor-only assets with restricted PyTorch deserialization.
Export verifies source asset hashes, retains the existing model tensor names, removes
source-path metadata, checks the portable pool/vocabulary, and strictly loads model weights.

From the directory containing `export.slurm`, set `GUTMIM_PYTHON` and `GUTMIM_EXPORT_ARGS`, then:

```bash
mkdir -p logs
sbatch export.slurm
```

## Validation

The synthetic contract tests use the Python standard library and the package dependencies. From the directory containing
`validate.slurm`, set `GUTMIM_PYTHON` and `GUTMIM_MODEL`, then:

```bash
mkdir -p logs
sbatch validate.slurm
```

The validation checks strict model loading, PAD isolation,
finite masked reconstruction, and save/load after relocation. It requires a SILVA-configured
bundle. A production release also requires comparison against the trusted source model on
the same canonical inputs. Do not infer that newly generated artifacts have been validated
merely because the source files compile.

## Scope

The package exposes representations and reconstruction. Disease prediction requires a
separately trained task head. Training orchestration, benchmarking, plotting, raw datasets,
site configuration, and checkpoint histories stay outside the inference distribution.

## Published checkpoint

The complete pretrained inference bundle is in `pretrained/gutmim/`; use Git LFS to retrieve
its large assets. Initial compute-node validation is recorded in `validation/inference.json`.
Synthetic contract tests run with `python -m unittest discover -s tests -v`.
To compare against a trusted source checkpoint, pass the paired `--source-settings` and
`--source-root` arguments to `tools/validate_model.py`; these paths are site-local inputs
and are never recorded in the public validation report. The source comparison checks
hidden states, abundance predictions, and fusion gate weights on identical canonical inputs.
