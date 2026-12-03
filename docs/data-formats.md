# Output formats and loading them in robogogogo

The [shared data standard v1](https://github.com/RoboGoGoGo/RoboGoGoGo/blob/main/docs/data-standard.md)
defines project ownership, compatibility gates and reuse across local, remote and
hosted environments. RoboPolicy owns learning and release production; RoboGoGoGo
owns execution and recording; the independent SDK owns portable package contracts.

Data-based training accepts the declared native dataset/recipe contract and writes a new run.
Simulation consumes a verified inference release through a compatible adapter.
A resume checkpoint retains optimizer/scheduler/RNG state; an inference release
does not imply resumability. Matching action dimensions alone does not establish
robot/controller compatibility.

robopolicy uses the shared `robogogogo-sdk` package contracts for portable exports.
Its native training data, resume checkpoints, inference releases and workbench
packages are different artifacts. Keep native formats during training; export a
verified inference release when sharing a compatible model for simulation.

The canonical [cross-project format and storage reference](https://github.com/RoboGoGoGo/RoboGoGoGo/blob/main/docs/data-formats.md)
defines environment, policy, pipeline, workflow and settings packages, observation/
action contracts, recordings and loaders. The SDK's `manifest_schema()`,
`entry_schema(kind)` and `verify_package(path)` are used by both repositories.
Package/blob identities also use the SDK's `PackageReference` and `BlobReference`:
their existing ID/version/hash and hash/byte-count shapes stay unchanged across
storage backends. Database scope IDs, object locations, cache state and queue
pointers remain in the consuming service's operational records. Keep the original
manifest bytes when exporting or uploading; a database JSON projection must not
be reserialized as the canonical package manifest.
Install the optional SDK with `python -m pip install -e '.[packages]'` from this
checkout; `robopolicy formats` prints the same catalog shown in robogogogo Help.

## Producer outputs

Paths in this table are suggested local destinations, not directories scanned by
robogogogo. Every command accepts an explicit output path. Raw data, model weights,
optimizer state and caches remain in ignored local `runs/`.

| Artifact | Files/schema and suggested location | Consumer |
|---|---|---|
| Downloaded public dataset | `runs/datasets/<name>/dataset-source.json` (`robopolicy-dataset-source-v1`) with native files in `data/`; immutable revision/license/file hashes | `robopolicy train --recipe <recipe> --dataset runs/datasets/<name>`; preserves native LeRobot or robomimic HDF5 |
| Public pretrained weights / tokenizer assets | `runs/pretrained/<name>/pretrained-source.json` (`robopolicy-pretrained-source-v1`) and native files in `data/`; exact revision, license and hashes | `train --pretrained` / `--model-assets` or `reproduce --model`; not a workbench package |
| Recipe catalog / dry-run plan | CLI JSON (`robopolicy-training-catalog-v1` / `robopolicy-training-plan-v1`); stdout, optionally save outside the chosen run directory | Recipe selection / preflight; not a checkpoint or package |
| Native training run | `runs/training/<name>/request.json`, `run.json` (`robopolicy-upstream-run-v1`), `external-checkpoint.json`, native configs/checkpoint | Native framework tools, evaluation, then `release prepare`; not a package directory |
| GoalBC dataset | `runs/color-reach/data/dataset.json` (`robopolicy-dataset-v1`) and `episodes/` archives | `robopolicy train`; source/goal/layout splits remain recorded |
| GoalBC resumable checkpoint | `runs/color-reach/train/checkpoints/step-.../artifact.json` (`robopolicy-artifact-v1`), `config.json`, `processor.json`, `environment.json`, weights and training state | `train --resume`, `evaluate`, or `export-workflow` for its bounded ColorReach task; not a native release export |
| Evaluation evidence | `runs/evaluations/<name>/evaluation.json`; a prepared release normalizes it to `robopolicy-results-v1` | Bound to checkpoint/environment/protocol by `release prepare`; offline objectives and simulated success remain distinct |
| Simulator asset snapshot | `runs/simulator-assets/libero/simulator-assets.json` (`robopolicy-simulator-assets-v1`), meshes/textures in `data/`; pinned source and file hashes | `reproduce --benchmark smolvla-libero --sim-assets`; separate from demonstrations and SDK packages |
| Public checkpoint re-evaluation | `runs/reproductions/<name>/request.json`, `evaluation.json` (`robopolicy-reproduction-results-v1`), native result/log/video files | Published-protocol comparison, with per-seed outcomes and explicit software deviations; does not recreate training |
| Inference release | `runs/releases/<model>/<version>/release.json` (`robopolicy-model-release-v1`), `workbench.json`, inference tensors/processors, README/license, provenance, `results/evaluation.json` | Native inference, Hub publication/download, robogogogo Models, or `release package` |
| Portable component/workflow | `runs/packages/<name>/package.json` (`robogogogo-package-v1`) and kind-specific entry, or a ZIP with the same root inventory | robogogogo **Packages → Install**; all five package entry schemas are provided by the SDK |
| Materialized local workflow | `runs/workflows/<name>.json` (`robogogogo-workflow-v1`) | **Workbench → Import workflow JSON**; native process/interpreter paths must remain valid |

For training on workbench recordings, export through robogogogo's LeRobot node or
Datasets page. Keep the accompanying `robogogogo.json` contract with the dataset.
It records robot/state/action/camera meaning and source episode hashes. Numeric
shape agreement alone is not a compatible controller or embodiment. Training
profiles for data-based training require their declared dataset/recipe contracts; this does not
add a universal trainer for every workbench dataset or policy family.

Native recipe runs capture source/recipe digests, actual seed/device and episode
splits. The [training-base guide](training-base.md) documents these records and
the common `train --recipe` interface.

## Export a directly installable ZIP

First train/evaluate with a supported native backend and prepare its release;
see [publishing](publishing.md) and [native manipulation](robomimic.md).

```sh
robopolicy release prepare --artifact runs/lift-trained \
  --evidence runs/lift-evaluation/evaluation.json --model-id my-lift \
  --version 0.1.0 --license apache-2.0 --output runs/releases/my-lift/0.1.0
robopolicy release package --release runs/releases/my-lift/0.1.0 \
  --id mylab/lift --version 0.1.0 --archive --evaluation \
  --output runs/packages/lift.zip
```

Copy `lift.zip` to any readable location on the machine running robogogogo. In
**Packages**, enter that server path, click **Install**, then **Open package
workflow**. The checkout CLI equivalent is
`./robogogogo package install /path/on/server/lift.zip`.
No application or simulator imports occur during export; weights and evidence
are copied only from the explicit verified release inventory.

| Export option | Result |
|---|---|
| Default `--kind workflow` | Complete native environment → goal → policy → simulation → report graph |
| `--kind environment` | Reusable environment preset and exact native binding |
| `--kind policy` | Reusable policy descriptor, weights/processors and required native binding |
| `--archive` | A portable ZIP written atomically; otherwise output is a directory |
| `--evaluation` | Workflow retains the release's reset seeds and cap; omit for environment/policy components |

The SDK also defines reusable pipeline and settings packages; they are authored
as configuration, rather than inferred from a trained model. robogogogo ships
[complete examples for all five kinds](https://github.com/RoboGoGoGo/RoboGoGoGo/tree/main/examples/packages).

Both repositories validate the same package envelope and entry structures.
Installation further checks dependencies/graph semantics. Packages contain
`package://` references, not publisher interpreter paths; the application resolves
them in its own workspace. Default W is `<checkout>/runs/visual-workbench` or
`~/.local/share/robogogogo` for an installed app; `--workspace` overrides it.
Installed content is managed under `W/packages/objects/` or `W/packages/bundles/`.
Do not write there manually. Packages with dependencies require those exact artifacts to be
installed first for a single-package ZIP. In the application, **Export with
dependencies** or `robogogogo package export --include-dependencies` creates a
`robogogogo-package-bundle-v1` ZIP containing the complete transitive set. Another
workspace installs it in one operation with all original hashes preserved.

robopolicy's `release package --archive` exports a self-contained model workflow
without external package dependencies, so its existing direct install remains
unchanged. For custom composed workflows, SDK 0.4 provides
`robogogogo_sdk.bundles.export_bundle(paths, output, root=manifest_sha)` and
`verify_bundle(directory)`. It accepts only explicit verified source directories;
it neither scans training runs nor fetches missing dependencies. Bundle import
rejects a conflict or invalid graph before publishing any new component.

The current native release converter supports verified robomimic pairings. A
SO-100 ACT, Diffusion or SmolVLA release remains unpaired until a matching simulator and
controller are verified. GoalBC retains its local process workflow route. Unsupported releases
fail explicitly, leaving no partial ZIP/directory. Package installation and replay
do not create additional independent evaluation trials or inherit a parent's score.

Pinned public model assets and the distinction between checkpoint re-evaluation
and full training reproduction are documented in [public reproduction](public-reproduction.md).

LIBERO state/action/camera conventions and run-local initial-state storage are
documented in [the LIBERO guide](libero.md).


## Worker verification and recovery

New native training requests include the actual local source-manifest path.
Workers check that manifest, file inventory, recipe and their own RoboPolicy code
before training and before publishing checkpoint metadata. `training_verification`
records the checked identities and actual Python/Torch/NumPy versions; releases
retain it without publisher paths. Historical artifacts without this optional
metadata remain readable and keep their original provenance status.

Source inventories describe immutable inputs. Keep notes and additional data
outside a verified source directory, or create a new properly inventoried source.
Hub `.cache` files do not join the native training view. A changed source leaves
its failed run and native files available for diagnosis.

GoalBC reference checkpoints require verified `trainer.json` and
`optimizer.safetensors` for resume. Its run metadata now retains terminal state,
completed steps, source identity, resume-artifact hash and last complete
checkpoint. Resume into a fresh run; completed checkpoints stay immutable.

## Online SAC/HER state

The [online guide](online-learning.md#data-and-ownership) defines the shared
request and native environment definition, inventoried resume checkpoint and
actor-only inference release. Browser runs live at `W/learning/<id>/work/`;
completed releases live at `W/models/local/online-<id>/0.1.0/`. CLI runs use the
explicit output directory. Resume restores replay and optimizer state into a new
run; it does not change the parent or require a demonstration dataset.
