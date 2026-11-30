# Publish model releases and organize their evidence

Use Hugging Face model repositories for weights/cards and GitHub for source,
recipes and small engineering validation records. Keep raw datasets, optimizer
state and local experiment directories outside source releases. One model family
has one Hub repository; immutable tags/commit IDs identify model versions.

## Prepare a portable release

```sh
robopolicy release prepare --artifact runs/lift-trained \
  --evidence runs/lift-evaluation/evaluation.json \
  --model-id bcrnn-robomimic-lift --version 0.1.0 --license apache-2.0 \
  --output runs/releases/bcrnn-robomimic-lift/0.1.0
robopolicy release verify --release runs/releases/bcrnn-robomimic-lift/0.1.0
```

The first packager supports original robomimic and LeRobot training artifacts
and the project's Apache-2.0 weights license. Weights licensing is explicit;
dataset/framework licenses are recorded separately. Model names must describe
their actual capability: for example `bcrnn-robomimic-lift` and
`act-so100-pickplace-smoke`, rather than a general VLA claim.

```text
<model-id>/<version>/
  release.json                 # All published files, hashes and sizes
  README.md                    # Hugging Face model card
  LICENSE
  model.safetensors            # Inference tensors, no optimizer state
  native-metadata.json         # robomimic architecture/processors
  environment.json             # Exact native simulation binding, when available
  external-checkpoint.json
  provenance.json              # Public data revision/license, original model hash
  training-recipe.json          # Native parameters, training-host paths replaced
  results/evaluation.json       # Checkpoint-bound evidence and protocol
  workbench.json               # Supported simulation adapter or explicit unpaired status
```

LeRobot uses its native configs and processor safetensors instead of
`native-metadata.json`. Those files remain loadable with upstream LeRobot.
Robomimic inference uses safetensors plus JSON; its native tensor state is kept
exactly, while optimizer/scheduler state is omitted. The original `.pth` hash
remains in provenance to bind prior evaluation to the exported model.

Preparation checks that evidence belongs to the supplied checkpoint and that
simulation versions agree. It rejects training-host paths in published text,
modified/unlisted files and unsupported release contents. It creates a new
directory atomically. Original checkpoints and run directories are preserved.

The current training runs did not capture an exact training-code Git revision;
that gap is stated in the cards instead of assigning a revision after the fact.
The public-data revision, full native hyperparameters, weights hashes and runtime
versions are available. Pin code revisions for future training runs as well.

## Keep three kinds of evidence separate

- **Offline prediction:** held-out episodes and a model-specific objective. ACT's
  native VAE loss is not a robot success rate.
- **Closed-loop simulation:** model hash, environment/controller binding, reset
  seeds, step cap, per-trial success/failure/unknown and runtime versions.
- **Integration checks:** native/process action agreement, camera/recording checks,
  and matching outcomes through a fresh workbench runtime.

Unknown outcomes remain unknown. Results are recomputed from trials, with a
Wilson 95% interval for known simulation outcomes. Twenty resets of one trained
checkpoint are not twenty independently trained models. The current Lift result
is 19/20 same-distribution simulated resets; it establishes neither real-robot
success nor general language/embodiment capability.

## Connect a downloaded or moved release to robogogogo

```sh
robopolicy release workflow \
  --release runs/releases/bcrnn-robomimic-lift/0.1.0 \
  --output runs/lift-workflow.json
```

Run this command in the model's backend environment, or pass `--python` with that
environment's interpreter. It resolves paths on the current machine, leaving the
release unchanged. Import the generated graph in robogogogo v0.18.0+. The default
is one demo reset; add `--evaluation` to use every recorded evaluation seed with
the 400-step cap. A selected demo is distinct from the full aggregate result.

The SO-100 ACT release has offline evidence and no verified simulation mapping.
It can be shared and loaded natively, while workflow generation explains the
missing binding. Matching tensor dimensions does not justify a Panda conversion.

Hugging Face supports model-card license/dataset metadata and structured metrics:
[model cards](https://huggingface.co/docs/hub/model-cards). Publication requires
an authenticated account with permission to the target namespace:
[upload guide](https://huggingface.co/docs/huggingface_hub/guides/upload).
