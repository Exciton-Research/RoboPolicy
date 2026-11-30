# Public manipulation data and external native checkpoints

The robomimic adapter uses the upstream trainer and native checkpoint format.
Training/evaluation do not import robogogogo. A separate export connects the
checkpoint to the workbench's isolated model-process interface.

## Local installation and public data

```sh
make setup-robomimic PYTHON=python3.12 TORCH=cu126
.venv-robomimic/bin/robopolicy dataset download-file \
  --repo-id amandlek/robomimic --filename v1.5/lift/ph/low_dim_v15.hdf5 \
  --revision 74fa018461f479cd9fd15b924a16103012096203 \
  --output runs/lift-ph --max-gb 1
.venv-robomimic/bin/robopolicy upstream train --recipe bc-rnn-lift \
  --dataset runs/lift-ph --output runs/lift-trained
.venv-robomimic/bin/robopolicy upstream evaluate --artifact runs/lift-trained \
  --output runs/lift-evaluation
```

The installer keeps the environment and build tools local, including CMake 3.x
for the upstream EGL probe. It needs an existing native compiler/make toolchain;
it does not install system packages. Linux x86_64 is the tested platform.
LeRobot and robomimic use separate profiles because their upstream dependency
pins differ. Use the desired profile's interpreter rather than combining extras.

The Lift dataset contains 200 successful demonstrations. Training uses its
published 180/20 train/valid masks and verifies that they do not overlap. The
native data file remains unchanged. The recipe uses BC-RNN with a deterministic
action head, 30,000 updates, sequence length 10 and batch size 100. This is a
**state-based policy with privileged object observations**. It does not consume
language or camera pixels. A scene camera is available for viewing the robot.

The backend pins robomimic v0.5.0 at upstream commit
`ae5799f0fae05c4559ee1f9645b0f77eb5251929`, robosuite 1.5.1 and MuJoCo 3.3.7.
The adapter refuses a dataset/simulator version mismatch. Custom JSON recipes
can select other native datasets/configurations, subject to the same checks.
Step overrides must divide into complete native epochs; short smoke runs can
use `--steps 2`. The default evaluation cap is 400 steps per fresh reset.

## Import a checkpoint trained outside robopolicy

```sh
.venv-robomimic/bin/robopolicy upstream import-checkpoint \
  --checkpoint /path/to/native-model.pth --output runs/imported-policy
```

This needs no new training or public-data download. It extracts the native
environment/controller and observation metadata, preserves the checkpoint,
and records file hashes. Original training-data provenance and model license
remain unknown when the checkpoint does not establish them. The imported
environment must match the installed robosuite version.

The importer uses PyTorch's `weights_only=True` loader, with no arbitrary-pickle
fallback. Legacy files containing unsupported Python objects must be re-exported
by their producer into a compatible native checkpoint. Checksums detect changes;
they do not establish who trained or licensed a checkpoint.

## Use the same model in robogogogo

```sh
.venv-robomimic/bin/robopolicy upstream export-workflow \
  --artifact runs/lift-trained --output runs/lift-workflow.json
```

Use `runs/imported-policy` instead to export an externally trained model. Open
robogogogo **v0.18.0+**, import the workflow JSON, and run it. The simulator's
robomimic runtime installs locally when needed; the policy uses this profile's
interpreter. Absolute local paths are intentional: export again after moving
files. Keep the policy environment installed.

The shared Gymnasium adapter is configured from the native metadata. It preserves
the robot list, controller settings, frequency and observation order; it is not
hardcoded to Panda. Lift/Panda is the first physically evaluated pairing. New
tasks and embodiments need their own validation before being advertised as tested.
Depth/scan modalities are not implemented. RGB serialization is unit-tested;
the measured trained-policy integration currently uses low-dimensional state.

The process server checks controller metadata, action bounds, state order,
simulator versions and the environment-definition hash before control. Native
robomimic preprocessing stays in the policy, including image conversion. The
workbench handles scene updates, recordings and native task feedback. Changing
Goal text does not turn this BC policy into a language-conditioned model or
change its native task evaluator.

## Validation

An initial 5,000-update GMM-head model scored 0/5 on physical validation resets.
A 30,000-update deterministic-head model scored 5/5 on those validation seeds.
After freezing that recipe, it scored **19/20** on fresh seeds 200000–200019,
with a 400-step cap. Seed 200001 failed. This is a small same-distribution
integration result, not a reproduction of a published benchmark score, evidence
of general VLA capability or transfer to another robot.
The [machine-readable validation record](robomimic-validation.json) identifies
the source file, checkpoint hash, recipe selection and all trial outcomes.

Native/process actions match within 1e-6 on the same observation. A changed
controller is rejected. The raw native checkpoint was also imported as an
external artifact without retraining. Raw data, checkpoints and recordings stay
in ignored `runs/`; the source release includes recipes and small validation
records. Upstream references: [dataset and version guidance](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html),
[native training configuration](https://robomimic.github.io/docs/tutorials/configs.html).

The workflow was also exercised from a host environment without robomimic:
the workbench installed a fresh managed runtime and recorded seed 200000 as a
success in 45 steps and seed 200001 as a failure at the 400-step cap, matching
the native evaluator and the preinstalled-runtime check.
