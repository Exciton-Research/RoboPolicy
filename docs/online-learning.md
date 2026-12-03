# Learn from native simulation

RoboPolicy 0.9 adds online SAC training with optional hindsight experience replay
(HER). RoboGoGoGo 0.22 supplies native robosuite or Gymnasium-Robotics
manipulation environments. Human demonstrations are not required. Rewards and
success conditions come from the simulator; this is reinforcement learning, not
unsupervised learning. RSI and automatic cross-robot transfer remain research work.

## Start in the browser

Run RoboGoGoGo and open **Train**. Choose a robot task, choose a setup check
or a learning budget, then review and start the experiment. The page shows the
scene, native goal, starting policy and expected outputs. Algorithm, worker,
random-seed and physics controls are under **Advanced settings**.

A setup check verifies installation, learning and saving; it does not establish
useful task competence. Learning experiments need adequate budgets and evaluation.
The dedicated experiment view compares actual saved before/after task results,
shows progress and saved checkpoints, and offers **Watch this policy** when its
release is ready. **Continue from checkpoint** asks for *additional* practice
and starts a new experiment. The CLI `--steps` option below remains a *total*
interaction target. A completed process can still produce a failed task policy.

## CLI setup and training

Use Linux, Python 3.12 and the matching RoboGoGoGo checkout beside RoboPolicy:

```sh
make setup-online PYTHON=python3.12
.venv-online/bin/robopolicy online train --preset kinova-groceries \
  --steps 250000 --workers 4 --seed 0 --device cpu \
  --eval-seeds 200000 200001 200002 200003 200004 \
  --output runs/kinova-sac
```

For another checkout location, pass `SETUP_ARGS="--sim-source /path/to/RoboGoGoGo"`.
The qualified profile pins Torch 2.13.0 CPU, Stable-Baselines3 2.9.2,
Gymnasium 1.4.0, robosuite 1.5.2, MuJoCo 3.3.7,
Gymnasium-Robotics 1.4.2 and NumPy 1.26.4. Existing training and simulator
environments are preserved. Qualified management and inference use CPU.

`--config file.json` accepts a TaskConfig or `robopolicy-online-request-v1`
request. The shared SDK `training_request(config, **settings)` constructs and
validates one. Use it to set replay capacity, warmup, batch/network size,
checkpoint/evaluation intervals and HER. HER requires a native Fetch/ShadowHand
GoalEnv and `normalize=false`; rewards are recomputed by its native goal function.
It does not synthesize human labels. `--dry-run` checks configuration only.

Resume with the same algorithm/environment settings:

```sh
.venv-online/bin/robopolicy online train --resume runs/kinova-sac \
  --steps 500000 --output runs/kinova-sac-resumed
.venv-online/bin/robopolicy online evaluate --artifact runs/kinova-sac-resumed \
  --seeds 300000 300001 300002 --output runs/kinova-sac-fresh-evaluation
```

Use a fresh output directory. Training seeds are below 100000; evaluation seeds
are at least 100000. Evaluation uses a separate native environment and retains
per-seed success, return, actual steps and initial-state identity. Separate seeds
are a basic isolation check, not evidence of distributional generalization.

## Data and ownership

| Artifact | Owner and location | Purpose |
|---|---|---|
| Request | Shared SDK `robopolicy-online-request-v1`; run `request.json` | Native task and bounded SAC/HER settings |
| Environment definition | RoboGoGoGo `robogogogo-online-environment-v1`; `environment.json` | Ordered state/actions, bounds, robot/controller, native runtime and contract SHA |
| Learner run | RoboPolicy `robopolicy-online-run-v1`; `run.json`, `metrics.jsonl`, evaluations | Progress, losses, actual native outcomes and source/runtime provenance |
| Complete checkpoint | RoboPolicy `robopolicy-online-checkpoint-v1`; `checkpoints/step-…-update-…/`, pinned by `latest.json` | Actor/critics, optimizers, entropy, replay, normalization and learner RNG |
| Inference release | Existing `robopolicy-model-release-v1`; prepared output | Actor safetensors, bounded architecture, normalization, environment binding and checkpoint-bound evidence |

Checkpoint inventories are verified before loading. Replay uses numeric NPZ
without pickle; optimizer tensors use Torch's weights-only loader. Actor
execution loads safetensors and JSON, requires no RoboPolicy import, and checks
native state/action/runtime compatibility. Camera additions do not change the
state-only policy contract. Optimizers and replay are not included in portable
inference releases or packages.

Resume restores learner/replay/normalization/optimizer/RNG state. Simulator workers
start new episodes; it does not reproduce uninterrupted simulator state bit for
bit. SIGTERM requests a complete learner checkpoint. An abrupt machine failure
retains the most recent complete checkpoint, not necessarily the latest step.
Replay/checkpoint storage grows with capacity and observation size. Training has
no per-step RGB encoding; camera recording occurs when inspecting a rollout.

Prepare and share through the existing release/package commands:

```sh
.venv-online/bin/robopolicy release prepare --artifact runs/kinova-sac \
  --evidence runs/kinova-sac/evaluation.json --output runs/releases/kinova-sac \
  --model-id kinova-sac --version 0.1.0 --license apache-2.0
.venv-online/bin/robopolicy release package --release runs/releases/kinova-sac \
  --output runs/packages/kinova-sac --archive --evaluation
```

Models can inspect that release, or Packages can install its ZIP. The workbench
performs this export automatically for completed managed runs. See
[formats/storage](data-formats.md) and [publishing](publishing.md).

## Scope and measured limits

Policies consume native robot and privileged object/goal state, not RGB or
language. Each release is bound to its trained robot, task and controller.
Native shaped reward can help exploration but does not establish task success.
Critic loss and process completion are not capability metrics.

A real 100000-transition, four-worker Kinova3 full grocery-sorting run completed
24750 SAC updates and achieved **0/3** evaluation successes, the same success
count as its untrained actor. Mean return declined from **1.668** to
**0.095**. This run validates execution and exposes a learning failure; it does
not demonstrate learned sorting. The system preserves this result alongside
checkpoints instead of selecting only successful outcomes. Native tests also
exercise checkpoint resume, replay/optimizer restoration, actor numerical parity,
HER reward recomputation and release export. Further task curricula, exploration
methods and broader algorithms require independent experimental evidence.

Native regression checks are explicit:

```sh
ROBOPOLICY_ONLINE_NATIVE=1 MUJOCO_GL=egl .venv-online/bin/python -m pytest -q tests/test_online.py
```

They start real simulators and a learner subprocess. The SIGTERM check requires
a successful exit within 20 seconds, verifies replay/checkpoint consistency,
rejects a changed native resume contract and resumes the stopped actor.

A separate FetchPush HER investigation retained a complete checkpoint after
**110920** transitions and **54458** updates (planned target
200000; interrupted after exposing the cancellation defect fixed by the native
SIGTERM regression). Its independent fresh evaluation achieved
**0/5** successes with mean return
**-50.0** on seeds 300100–300104. The 50000- and
100000-transition evaluations also achieved 0/5. This is an unsuccessful learning
result, not a completed 200000-transition experiment or a reproduced benchmark.
The original outputs and interruption record remain local.

## Physics and model-based learning

Version 0.10 adds TD-MPC2 latent dynamics and planning, alongside physical
observations, per-episode diagnostics and controlled mass/friction variation
from RoboGoGoGo 0.23. [Setup, recovery, data and matched pilot](physics-learning.md).
