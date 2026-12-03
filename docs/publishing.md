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

The packager supports original robomimic BC-family / IQL and LeRobot ACT / Diffusion / SmolVLA
training artifacts and the project's Apache-2.0 weights license. Weights licensing is explicit;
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

New native training runs capture a training source digest, Git revision/dirty state
when available, recipe digest, seed and device. Releases preserve those fields.
Historical runs without a captured training-code revision retain that limitation
in their cards; no revision is assigned after the fact. Public-data revisions,
native hyperparameters, weight hashes and runtime versions remain available.
See [training provenance](training-base.md#data-provenance-and-outputs).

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

With robogogogo v0.19.0+, open **Models → Hugging Face model releases**, inspect
the public Hub ID/revision (or a prepared local release), add it to the library
and download it. Supported bundles provide **Open simulation workflow** with
the native robot/environment, Goal, verified policy, 400-step simulation and
playback. The workbench supplies its own isolated inference runtime; it does not
require robopolicy or a manually configured model interpreter. Unpaired ACT
bundles remain downloadable for native use without a fabricated simulator mapping.

The workbench displays the downloaded local release path. Use it with
`upstream train --init-release` in an independent backend environment, as shown
in the [fine-tuning guide](finetuning.md). The GUI currently accepts public Hub
models; the CLI can also fetch models available to your authenticated account.

For a standalone/native model process, the existing CLI export remains available:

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

## Export an installable workbench package

See [data formats and output locations](data-formats.md) for the full schema and
storage map. For direct transfer, add `--archive` and choose a `.zip` output:

```sh
robopolicy release package --release models/bcrnn-lift --id example/lift-evaluation \
  --evaluation --archive --output runs/packages/lift-evaluation.zip
```

Install that ZIP directly in robogogogo's Packages page; no intermediate
application installation or export is required in the training environment.

Install the optional authoring SDK with `python -m pip install -e '.[packages]'`
from this checkout (included by the `dev` extra). It does not install robogogogo,
MuJoCo, a GUI or another training framework.

```sh
robopolicy release package --release models/bcrnn-lift \
  --id example/lift-evaluation --version 0.1.0 --evaluation \
  --output runs/packages/lift-evaluation
```

Install that directory through **Packages** in robogogogo 0.20.0+, or transfer it
using the workbench's verified ZIP export:

```sh
robogogogo package --workspace runs/first install runs/packages/lift-evaluation
robogogogo package --workspace runs/first export --id example/lift-evaluation \
  --version 0.1.0 --output runs/lift-evaluation.zip
robogogogo package --workspace runs/second install runs/lift-evaluation.zip
```

The package contains only the verified release inventory, its license and an
entry document with `package://` references. Installation resolves paths in the
destination workspace; no publisher interpreter or workspace paths are shared.
Exports are atomic and never overwrite an existing release or package directory.

Without `--evaluation`, a workflow runs one demonstration with a 400-step cap.
With it, the graph preserves the release's recorded simulation seeds and cap,
including the native environment horizon. The local workbench accepts at most
32 distinct reset seeds below 2^32 and a cap up to 10,000 steps; larger protocols
are rejected rather than silently truncated. Use `--kind environment` or
`--kind policy` for reusable components, without `--evaluation`.

This converter supports the existing verified robomimic native binding. The
unpaired SO-100 ACT release remains available for native tools; it cannot be
turned into an executable simulation package. Bundled evidence stays unchanged;
packaging or replaying reference seeds does not add independent benchmark trials.

[Recorded validation](package-validation.json): the built wheel exported a real
Lift package in an environment with no installed torch, numpy, robogogogo or
MuJoCo. After ZIP transfer, the workbench retained all 20 evaluation seeds and
replayed two existing reference seeds, matching the 45-step success and 400-step
timeout with changing camera frames and state. This reused the verified native
runtime and cached assets; it was not a fresh runtime installation or a new score.

## Publish and consume a version

Use a Hub-enabled environment and your actual account/organization namespace.
The examples below use `YOUR_ORG` as a placeholder; creating a GitHub organization
does not establish a Hugging Face organization or upload credentials.

```sh
hf auth login
robopolicy release publish --release runs/releases/bcrnn-robomimic-lift/0.1.0 \
  --repo-id YOUR_ORG/robopolicy-bcrnn-robomimic-lift --dry-run
robopolicy release publish --release runs/releases/bcrnn-robomimic-lift/0.1.0 \
  --repo-id YOUR_ORG/robopolicy-bcrnn-robomimic-lift
```

Dry-run verifies the bundle and prints the exact file list/byte count without
authentication, creating a repository or uploading anything. Real publication
uses the logged-in account, uploads only manifest-listed files and creates a
version tag on the resulting commit. Existing version tags cannot be overwritten.
One repository contains one model family. `--private` applies when creating a
repository; existing repository visibility remains managed on the Hub.

Publication/download receipts are stored beside the immutable bundle. If file
upload succeeds but tag creation fails, the receipt retains the uploaded commit
and reports the incomplete stage. The catalog does not call that a completed
version release. Tokens are never serialized in artifacts or receipts.

```sh
robopolicy release fetch --repo-id YOUR_ORG/robopolicy-bcrnn-robomimic-lift \
  --revision COMMIT_SHA --output models/bcrnn-lift --max-gb 1
robopolicy release workflow --release models/bcrnn-lift \
  --output runs/lift-workflow.json --evaluation
```

Fetch resolves a branch/tag to a commit before downloading, checks the inventory
against Hub file sizes and the byte budget, and verifies every file hash. Python,
shell scripts and pickle checkpoints are not accepted in release downloads.
The runtime code comes from the installed, versioned backend profile.

## Organize results

```sh
robopolicy results --root runs/releases --output runs/results/index
```

This generates `index.json` for tools and `index.md` for review. Each row retains
its model hash, source checkpoint, protocol and evidence scope. It distinguishes
prepared local bundles from published revisions, and does not rank unrelated
tasks by an apparent shared accuracy metric.

Recommended workspace structure:

```text
runs/datasets/                    # Native downloaded data and source manifests
runs/training/<experiment>/       # Native configs, checkpoints and logs
runs/evaluations/<protocol>/<id>/  # Fresh-reset trials and recordings
runs/releases/<model>/<version>/  # Immutable, upload-ready inference bundles
runs/results/                     # Regenerable catalog, publication plans
```

Existing experiment directories remain intact; the catalog provides an organized
view without moving the source evidence. Start with Lift as the first simulation
baseline release. Label the short ACT checkpoint as a tutorial/development model
with offline evidence only. A model release is not a new research result by itself.

Recorded integration: the safetensors Lift release reproduced all 20 native
trial outcomes **and step counts** through robogogogo: 19 successes, one failure.
See [the integration record](model-release-validation.json). The same 20 seeds
were replayed to verify interfaces; this is not 40 independent evaluations.

SmolVLA exports include saved tokenizer files and pinned VLM configuration assets.
Use `robopolicy.lerobot_backend.load_lerobot_policy` to resolve their location after
moving a release. They remain unpaired until a simulator/controller mapping is
verified. See [public model training and reproduction](public-reproduction.md).


## Training verification and unknown outcomes

New native inference releases preserve their checkpoint's `training_verification`
record, including the actual worker code, verified source/recipe identities and
runtime versions. Legacy releases remain readable without inventing missing
verification. Inference inventories still exclude resumable optimizer/RNG state.

For simulation evidence, `success_rate` and `wilson_95_interval` both use all
requested trials. `known_outcome_success_rate` and
`known_outcome_wilson_95_interval` describe the known subset separately. Unknown
outcomes remain null and errors remain in the requested-trial denominator.
The primary interval describes confirmed successes per requested trial; it does
not resolve unknown physical outcomes. Offline prediction objectives do not
become physical success evidence.
