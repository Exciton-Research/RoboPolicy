# Reproducible manipulation reference: Panda Lift

This is the primary complete training-to-simulation path. It uses native
robomimic BC-RNN, public Lift proficient-human demonstrations and Panda control.
The policy receives privileged simulator object state and robot state; it does
not consume camera images or interpret language. Cameras are for inspection.

RoboPolicy owns training and inference releases. RoboGoGoGo owns fresh simulation,
recordings and visual comparison. Native frameworks own their algorithms and
checkpoint encodings. The shared SDK owns portable package verification.

## Train from verified public data

Use the independent environment and pinned dataset in [robomimic.md](robomimic.md).
These commands run from the RoboPolicy checkout:

```sh
make setup-robomimic PYTHON=python3.12 TORCH=cu126
.venv-robomimic/bin/robopolicy dataset download-file \
  --repo-id amandlek/robomimic --filename v1.5/lift/ph/low_dim_v15.hdf5 \
  --revision 74fa018461f479cd9fd15b924a16103012096203 \
  --output runs/reference-lift-data --max-gb 1
.venv-robomimic/bin/robopolicy train --recipe bc-rnn-lift \
  --dataset runs/reference-lift-data --output runs/reference-lift-train \
  --seed 0 --device cuda
```

Use fresh output directories. The default recipe trains for 30,000 updates;
reducing steps checks execution and does not reproduce the longer-run score.
Keep `request.json`, `split.json`, `upstream-config.json`, the native checkpoint
and `external-checkpoint.json` together. Training and simulation environments
remain separate. Existing datasets and installed environments can be reused.

## Evaluate the exact checkpoint

```sh
.venv-robomimic/bin/robopolicy upstream evaluate \
  --artifact runs/reference-lift-train --output runs/reference-lift-evaluation \
  --seeds 200000 200001 200002 200003 200004 --steps 400 --device cpu
```

The report records checkpoint/environment hashes, runtime versions, requested
seeds, native success and actual step counts. Failed trials retain their error
and an unknown outcome. The command fails when trials have errors; inspect
`evaluation.json` and `trials.json` in the output directory. The overall success
rate uses every requested seed; the known-outcome rate is labeled separately.
Interrupted reports remain incomplete and cannot be attached as completed release
evidence. Historical reports remain readable; absent metadata is not retroactively
measured.

Five episodes are an integration check. For algorithm or published-score claims,
use the relevant benchmark protocol, independent training seeds and held-out
evaluation episodes. Keep dataset splits, observation access and rollout budgets
identical when comparing checkpoints. Native success does not prove arbitrary
instruction following or cross-robot transfer.

## Open with the evaluated settings

For a local workflow using the same native policy environment:

```sh
.venv-robomimic/bin/robopolicy upstream export-workflow \
  --artifact runs/reference-lift-train \
  --evaluation runs/reference-lift-evaluation/evaluation.json \
  --output runs/reference-lift-workflow.json
```

`--evaluation` preserves the exact seeds and step cap and rejects conflicting
overrides or evidence for another checkpoint/environment. The workflow retains
local paths; regenerate it after moving an artifact. For fresh conditions, omit
`--evaluation` and explicitly choose `--seeds` and `--steps`.

For exchange between workspaces, use an inference release and portable ZIP:

```sh
.venv-robomimic/bin/robopolicy release prepare \
  --artifact runs/reference-lift-train \
  --evidence runs/reference-lift-evaluation/evaluation.json \
  --model-id reference-lift --version 0.1.0 --license apache-2.0 \
  --output runs/releases/reference-lift/0.1.0
.venv/bin/robopolicy release package \
  --release runs/releases/reference-lift/0.1.0 \
  --id example/reference-lift --evaluation --archive \
  --output runs/reference-lift.zip
```

The packaging interpreter needs the SDK `packages` extra, described in
[publishing.md](publishing.md). Declare a license you can grant for the weights.
Install the ZIP in RoboGoGoGo's **Packages** page, open its workflow and run it.
Native checkpoint processors, controller semantics and inference weights remain
bound to their declared environment. Verify the moved package and run fresh
physics; importing evidence does not create a new successful evaluation.

## Quality checks

A supported reference must pass native/process action parity, rejection of
changed contracts, correct native camera rendering after reset and stepping,
episode alignment, playback, and export/install in a fresh workspace. A workflow
finishing or camera bytes changing alone cannot establish image correctness.
Keep failed and successful recordings available when comparing policies.

All validation runs locally. Existing integrations and the optional ColorReach
example remain available; they do not extend the reference experiment's claims.

## Recorded integration check

The [validation record](reference-experiment-validation.json) re-evaluates an
existing trained release on seeds 200000 and 200002 with a 73-step smoke-test cap.
RoboPolicy and a newly installed RoboGoGoGo package both completed those cases in
45 and 50 steps. This narrower protocol does not repeat the release's original
20-case, 400-step evaluation or establish a new benchmark score.
