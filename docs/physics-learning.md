# Learn physical dynamics through interaction

RoboPolicy 0.10 adds an actual TD-MPC2 world-model learner and planner alongside
SAC/HER. RoboGoGoGo 0.23 supplies native dynamics, physical observations,
recordings and independent evaluations; SDK 0.9 keeps the same policy and data
contracts in both packages. This path requires no human demonstration collection.
Native reward supervision remains essential. It is privileged-state RL, not
unsupervised learning or demonstrated general robot intelligence.

## Start

The browser entry is **RoboGoGoGo → Train**. Choose a task and practice budget, then open Advanced settings to select
TD-MPC2 for latent dynamics learning/planning or SAC for policy learning.
PickPlace tasks offer contact/velocity/grasp inputs and mass/friction variation.
Completed runs export their exact model automatically. **Watch this policy**
records it; **Test physical changes** compares nominal, heavy and slippery
conditions with independent native outcomes.

For the command line, use the separate Linux/Python 3.12 CPU profile:

```sh
make setup-model-based PYTHON=python3.12
.venv-model-based/bin/robopolicy online train --algorithm tdmpc2 \
  --preset kinova-groceries --steps 250000 --workers 1 \
  --eval-seeds 200000 200001 200002 200003 200004 \
  --output runs/kinova-tdmpc2
.venv-model-based/bin/robopolicy online train --resume runs/kinova-tdmpc2 \
  --steps 500000 --output runs/kinova-tdmpc2-resumed
.venv-model-based/bin/robopolicy online evaluate --artifact runs/kinova-tdmpc2-resumed \
  --seeds 300000 300001 300002 --output runs/kinova-tdmpc2-fresh
```

Use `SETUP_ARGS="--sim-source /path/to/RoboGoGoGo"` if it is not a sibling checkout.
CLI preset training uses the preset's declared inputs; request physical inputs
explicitly in `kwargs.physics` through `--config`. Browser PickPlace training
selects them by default. `robogogogo_sdk.model_based.training_request` constructs
the strict `robopolicy-model-based-request-v1` with bounded settings. The
qualified runtime pins the existing online dependencies plus TensorDict 0.8.3.
SAC remains available in `.venv-online`; other training environments are preserved.

## Native algorithm and checkpoint semantics

The implementation ports the official [TD-MPC2 core](https://github.com/nicklashansen/tdmpc2/tree/332f19e4aba4bffe2dc736f45ea7f7bdc585903a),
revision `332f19e4aba4bffe2dc736f45ea7f7bdc585903a`, under its MIT license.
RoboGoGoGo retains source hashes and the small CPU/import/safe-loading patches.
The learner uses the upstream 1M state architecture (latent 128, encoder 256,
MLP 384, two Q heads), latent consistency/reward/value/termination learning and
policy priors for model-predictive planning. Default bounded planning uses horizon
3, 64 candidates, 8 elites, 8 policy trajectories and 3 iterations. These CPU and
planner choices are explicit experimental settings, not a reproduction of the
publisher's GPU benchmark protocol. No upstream locomotion task catalog is added.

RoboPolicy supplies numeric whole-episode replay and the training loop. Trajectory
samples never cross simulator resets. Short attempts remain in replay, although
only windows long enough for the configured horizon can train the model. All
completed interactions, including unsuccessful attempts, are retained.

`robopolicy-model-based-checkpoint-v1` inventories nine files: model safetensors,
environment/actor/normalization JSON, optimizer tensors, numeric replay, request,
state and Torch RNG/scaling tensors. Loading verifies every hash. NumPy loading
disallows pickle; optimizer loading uses Torch's weights-only mode. Resume restores
model and policy optimizers, replay, Q scaling, private sampling RNG and Torch RNG.
Simulator episodes start afresh. A pending partial trajectory stays in the saved
checkpoint as evidence and is not joined onto a new simulator episode.
SIGTERM finishes the current interaction/update boundary and saves a complete
checkpoint. A crash retains the most recent complete periodic checkpoint.

Inference releases contain safetensors and bounded JSON configuration, without
replay, optimizer objects or a RoboPolicy dependency. TensorDict architecture
metadata is reconstructed from the declared local model; the tensor inventory
must match exactly. The standard `release prepare`, `release workflow` and
`release package` routes support `tdmpc2-native` / `tdmpc2-safetensors`, requiring
RoboGoGoGo 0.23. Learned state policies are labeled as such in evaluation scope.

## Physical contracts and evaluation

[Physical settings, SI units, native contact semantics and storage](https://github.com/RoboGoGoGo/RoboGoGoGo/blob/main/docs/physics-learning.md)
are owned by the simulator and SDK. Object masses/inertias and material friction
are experiment metadata, hidden from the policy observation vector. The latent
model learns from transitions; this does not constitute explicit mass estimation
or hard enforcement of Newtonian constraints. Native dense reward and task
success remain unchanged.

Run the retained comparison script from the qualified model-based environment:

```sh
.venv-model-based/bin/python scripts/compare_physics.py \
  --output runs/physics-comparison --steps 4000
```

It trains full four-object Kinova3 sorting with three variants: SAC state inputs,
SAC plus physical inputs, and TD-MPC2 plus physical inputs. Each uses one worker,
seed 0, 1000 random warmup transitions, batch 256 and the same interaction budget.
Training dynamics are nominal; native dense reward is enabled. SAC uses its
normalization/network defaults; TD-MPC2 uses its own native architecture and
planner. This is interaction-matched, not compute- or parameter-matched.

The pilot retains baseline and final nominal evaluation seeds 200010–200012,
then fresh seeds 300010–300012 under nominal, 3× object mass and 0.25× global
sliding friction. Every requested native outcome and physical summary is kept.
`comparison.json` includes runtimes, training time, losses/updates, checkpoint
hashes and per-case results; prepared releases remain under the experiment's
`releases/` directory. `--evaluate-only` repeats the declared evaluations of
already completed variants without retraining. One training seed and 4000
interactions are engineering checks, not sufficient task-learning/generalization
evidence. Report failures as well as improvements.

## Local validation

```sh
ROBOPOLICY_MODEL_BASED_NATIVE=1 MUJOCO_GL=egl \
  .venv-model-based/bin/python -m pytest -q tests/test_model_based.py
```

Native checks exercise actual model updates, resume, planner parity, portable
export and graceful cancellation with replay accounting. They qualify the
implementation path; task competence and robust control require separate tests.
The earlier 100000-transition SAC grocery failure remains preserved in the
[online learning evidence](online-learning.md). RSI orchestration remains deferred.

## Retained 4000-interaction pilot

Each variant completed the same interaction budget on full Kinova3 sorting.
One training seed was used. Native successes remained **0/3** in every fresh
physical case, for **0/27** successes overall. Fresh-case mean returns were:

| Variant | Nominal | 3× object mass | 0.25× sliding friction |
|---|---:|---:|---:|
| SAC state | 1.327 | 1.332 | 0.737 |
| SAC with physical inputs | 2.940 | 2.380 | 1.026 |
| TD-MPC2 with physical inputs | 0.325 | 0.076 | 0.072 |

No fresh trial acquired a native bilateral grasp or recorded a native placement.
Some policies made force-producing contact; higher shaped return did not translate
into successful manipulation. These results do not support ranking algorithms
or claiming robust physical adaptation. They expose an exploration/acquisition
problem that a lower dynamics-model loss alone does not resolve. Contact-rich
exploration is a hypothesis for a subsequent controlled experiment.

SAC completed 3000 optimizer updates; TD-MPC2 completed 3001 because its update
starts at the warmup boundary. Architectures, normalization and planning compute
differ. Runtime totals include setup/evaluations and shared-host contention.
[Exact protocol, hashes and all fresh trial outcomes](validation/physics-learning-0.10.json).

The three exact checkpoints appear in RoboGoGoGo **Library → Models → Trained locally** as `pickplace-sac-state-pilot`,
`pickplace-sac-physics-pilot` and `pickplace-tdmpc2-physics-pilot`. Their evidence
shows zero successes; they are retained experiments, not task-solving starters.
