# RoboPolicy

Train and release policies for **reproducible robot manipulation experiments**.
RoboPolicy owns dataset provenance, training recipes, native checkpoints and
checkpoint-bound evaluation evidence. RoboGoGoGo runs compatible policies and
makes their behavior inspectable.

Part of the project mission: **robot RSI and general robot intelligence across
tasks, environments and embodiments**. Training and releases support that research loop; generalization and
learned improvement remain research objectives. [Mission and priorities](https://github.com/RoboGoGoGo/robogogogo-micro-repo/blob/main/MISSION.md).

Start with the [Panda Lift reference experiment](docs/reference-experiment.md):
public demonstrations → native BC-RNN training → evaluation → a portable package
that opens in RoboGoGoGo with its robot and control contract already configured.

[Context learning, fine-tuning and skill acquisition](docs/context-adaptation.md)
clarifies what changes at inference time versus training, and what remains a
proposed research integration. A native checkpoint is not automatically a video
rule learner.

Supported model families include state-based behavior cloning, vision-based
imitation, offline reinforcement learning and pretrained VLA adaptation. Their
observation access and verified evaluation routes remain explicit.

The [shared data standard](https://github.com/RoboGoGoGo/RoboGoGoGo/blob/main/docs/data-standard.md)
keeps training, execution and storage separate. RoboPolicy produces native training
artifacts and verified inference releases; RoboGoGoGo consumes compatible releases
for simulation. Both reuse the independently installable package SDK.

**Use public datasets and established training frameworks independently of any
simulator.** RoboPolicy preserves native data formats, configs and checkpoints,
records provenance, and connects compatible models to evaluation. Everything
runs locally; nothing uploads automatically.

Public data can be used independently of RoboGoGoGo: install the `hub` extra and
use `robopolicy dataset inspect` / `dataset download` with a Hugging Face dataset
ID. Downloads preserve LeRobot format and record an immutable revision, license,
file hashes and a size budget. [Public-data guide](docs/public-data.md).

`make setup-lerobot` creates an independent environment for upstream training.
`make dataset-download` and `make train-upstream` train native LeRobot ACT on
public SO-100 demonstrations with held-out episodes and training-only numeric
normalization. The resulting checkpoint works with upstream LeRobot tools.

Two native training backends are implemented:

| Path | What works | Guide |
|---|---|---|
| LeRobot | SO-100/LIBERO data → ACT, Diffusion or pretrained SmolVLA → native inference and validation | [Public data](docs/public-data.md) |
| robomimic | Lift data → BC, BC-RNN or IQL → native simulation evaluation and portable releases | [Manipulation and interoperability](docs/robomimic.md) |

See the [training-base guide](docs/training-base.md) for model families, a unified
`robopolicy train --recipe ...` command, seed/device controls and provenance.
`robopolicy policies` lists available recipes and their scope. Pretrained SmolVLA
fine-tuning and public Diffusion PushT checkpoint re-evaluation are now available;
see [public data and reproduction](docs/public-reproduction.md). Online RL remains
a future integration.

[LIBERO multi-task training and simulation](docs/libero.md) adds pinned public
demonstrations and assets, a SmolVLA adaptation recipe, and native evaluation
across spatial, object, goal and long-horizon suites.

```sh
make setup-lerobot PYTHON=python3.12 TORCH=cu126
make dataset-download DATASET=runs/so100
make train-upstream DATASET=runs/so100 UPSTREAM_RUN=runs/act-so100
```

Neither training profile installs RoboGoGoGo. LeRobot and robomimic keep their own
dependency environments. The [RoboGoGoGo](https://github.com/RoboGoGoGo/RoboGoGoGo)
visual workbench is an optional consumer of compatible checkpoints, alongside
native upstream tools. Native robomimic workflows require RoboGoGoGo v0.18.0+.

Fine-tune a downloaded release with the same native recipe and verified public
dataset: add `--init-release models/my-model` to `robopolicy upstream train`.
This loads the published weights, checks native compatibility and records parent
hashes. It starts a new optimizer; it does not resume the original training state.
See the [fine-tuning guide](docs/finetuning.md).

Use `robopolicy release prepare` to build a portable model card, inference weights,
checkpoint-bound results and simulation binding. `release workflow` generates
paths after download. [Publishing and evidence organization](docs/publishing.md).
RoboGoGoGo v0.19.0+ can also inspect/download these bundles directly on its
Models page and open a native simulation workflow without installing RoboPolicy.

With the optional `packages` extra, `robopolicy release package` exports a verified
release as an installable RoboGoGoGo 0.20.0+ workflow, environment or policy package.
It uses the independent SDK without installing the simulator or GUI. Add
`--evaluation` to retain the recorded seeds and step cap. See the
[package export instructions](docs/publishing.md#export-an-installable-workbench-package).

[Data formats and output locations](docs/data-formats.md) maps datasets, native
checkpoints, releases and workbench packages to their consumers. Run
`robopolicy formats` for the shared reference. Add `--archive` to
`release package` to create a ZIP that installs directly in RoboGoGoGo's Packages
page, using the same component schemas and verifier.

This is an early research tool. The optional **GoalBC is not a foundation VLA**. Its reference
task is reaching above either of two colored cubes with a physical two-joint arm.
It supports two known instructions, not arbitrary language, grasping or ToolHang.
It makes the learning-to-simulation path testable before adding larger models.

## Optional ColorReach integration example

Use Python **3.11–3.13** on Linux or macOS (WSL2 on Windows). Python 3.14 is not
supported by the pinned PyTorch version. From this checkout:

```sh
make setup PYTHON=python3.12
make doctor
```

For a Linux NVIDIA GPU, use `make setup PYTHON=python3.12 TORCH=cu126` instead.
The installer creates `.venv/` and caches under `runs/setup/`; it does not install
system packages or drivers. CUDA needs a compatible existing NVIDIA driver.
CPU training and inference work; macOS uses CPU in this release.

Developing both repositories side by side:

```sh
make setup PYTHON=python3.12 TORCH=cu126 SETUP_ARGS='--dev --sim-source ../robogogogo'
```

Alternatively, in an existing Python environment:

```sh
python -m pip install -r requirements.txt
```

The requirements file installs this project with the pinned simulation extra.
PyTorch's default pip distribution may download CUDA libraries on Linux; the
Make installer explicitly selects CPU or CUDA first. Native camera rendering
requires working OpenGL/EGL; the CLI selects EGL on Linux. No robot asset or
external dataset download is needed for the reference task.

## Collect, train and evaluate

```sh
make collect
make train DEVICE=auto
make evaluate
make workflow
```

Defaults: 256 training layouts + 32 validation layouts, each with both goals;
20,000 optimizer steps; evaluation on 32 fresh layouts for each of three
instruction conditions. Every rollout has a 400-step cap. Training prints action
and validation loss; evaluation prints native simulated outcomes. Outputs are in
`runs/color-reach-v1/`. Existing datasets and training/evaluation runs are
immutable: use `RUN=runs/another-run` to start another experiment.

For the complete repeated experiment in a fresh directory:

```sh
make experiment RUN=runs/repeated-reference DEVICE=cuda
```

This collects once, trains seeds 0/1/2 independently, evaluates each checkpoint,
and saves `experiment.json` plus one workflow per seed. For an installation
smoke test, reduce `TRAIN_LAYOUTS=8 VALIDATION_LAYOUTS=2 STEPS=10 LAYOUTS=1`;
that checks execution, not trained performance.

Direct CLI and resuming an interrupted training run:

```sh
.venv/bin/robopolicy --help
.venv/bin/robopolicy train --dataset runs/color-reach-v1/data \
  --output runs/resumed --steps 30000 --device cuda \
  --resume runs/color-reach-v1/train/checkpoints/step-0020000
```

Resume restores model, optimizer and sampling/RNG state. Use the same dataset,
seed, device, batch size and optimizer settings. `--steps` is the target total,
not additional steps. Checkpoints use safetensors and JSON, include file hashes,
and are published atomically; `checkpoints/latest.json` points to a complete one.

## Try the learned model in RoboGoGoGo

`make workflow` writes `runs/color-reach-v1/workflow.json`. Start RoboGoGoGo
**v0.17.0 or later**, open Workbench, click **Import workflow JSON** in the graph
toolbar, import that file and run it. First use can install its local Gym runtime.
The graph connects Environment, Goal, Policy, Simulation and an episode report.
Change the Goal to **Reach above the blue cube.** to try the other instruction.
The environment's evaluator changes with this recognized goal; unsupported
instructions are explicitly rejected by this checkpoint.

The workflow launches `.venv/bin/python -m robopolicy serve` in an isolated model
process. It contains absolute local interpreter/checkpoint paths: regenerate it
after moving the checkout or transferring a checkpoint. Keep that environment
installed. Model weights remain separate from RoboGoGoGo. Inspect commands from
untrusted workflows before running them.

## What the evaluation measures

Train, validation and evaluation seeds are disjoint **layout** splits. Both goals
and all controls start with identical RGB and robot state for a given seed. Cube
colors randomly exchange sides, preventing a fixed color-to-direction shortcut.
Success requires reaching the instructed cube for three consecutive steps;
reaching the other cube ends that trial as a failure.

| Condition | Model instruction | Why run it |
|---|---|---|
| `goal` | Requested red/blue goal | Actual instruction-following score |
| `fixed-red` | Always red | Detect ignoring changing goals |
| `swapped` | Opposite goal | Check whether language changes target selection |

Reports include per-trial success and **paired success**: both goals must succeed
from the same layout. A fixed-target policy cannot pass that pair. Swapped
instructions are expected to fail the *requested* goal; this is a control.
See [reference validation](docs/reference-validation.md) for measured runs,
hardware, recipe and limits.

## GoalBC boundaries and extension points

- Model inputs: RGB, six robot proprioceptive values, actual instruction tokens.
  Object poses, success flags and teacher information never enter the learner.
- The scripted teacher uses privileged object poses **only to generate labels**.
  Dataset provenance records this distinction.
- `model.py` defines GoalBC; `data.py` verifies episodes and fits the training-only
  processor; `train.py` handles learning/checkpoints; `policy.py` validates
  contracts; `bridge.py` implements RoboGoGoGo's model-process API.
- Contract mismatches fail before control. This checkpoint cannot operate a Panda
  or Sawyer just because another environment accepts numeric actions.
- The reference loader materializes frames in memory. It targets small experiments,
  not streaming multi-terabyte datasets or distributed training.
- Native ACT, Diffusion, SmolVLA, BC, BC-RNN and IQL training paths have scoped
  validation records. SmolVLA consumes task text; controlled multi-instruction
  task evaluation and openpi serving remain future integrations. Existing
  RoboGoGoGo recordings can use its LeRobot dataset export.

Develop with `make test lint build` after installing `--dev`. See
[CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Software is
Apache-2.0; external datasets and model weights retain their own licenses.
