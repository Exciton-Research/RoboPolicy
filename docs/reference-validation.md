# Reference validation — 2026-11-30

This is an engineering validation of the first learning-to-simulation pipeline,
not evidence for general-purpose VLA capability or a new robotics benchmark.
The machine-readable [summary](reference-validation.json) includes dataset,
contract and checkpoint SHA-256 values and exact runtime versions.

## Protocol

The procedural MuJoCo planar arm reaches above a red or blue cube. GoalBC takes
64×64 RGB, six robot proprioceptive values and instruction tokens. It receives no
object poses or success flags. The geometric data-generation teacher does use
object poses; that privilege is recorded explicitly and is not available to the
learner. This is reaching in XY above cubes, not grasping or contact manipulation.

Collection produced 576 successful physical episodes / 8,150 transitions:
256 training layouts (seeds 0–255) and 32 validation layouts (100000–100031), each
with both instructions. The model uses a small convolutional encoder,
language-conditioned FiLM, spatial attention and a proprioceptive action head.
Training: AdamW, learning rate 0.0005, weight decay 0.0001, batch 128,
20,000 steps, with 25% of each batch drawn from initial frames. This reduces the
shortcut of predicting ongoing motion from velocity alone. No pretrained model,
external demonstrations or target-pose features are used.

An initial 1,500-step run scored only 4/16 on eight **validation** layouts, with
zero successful goal pairs. A 20,000-step run scored 16/16 on those layouts.
The recipe was then frozen. Three independently initialized training seeds
(0/1/2) were evaluated on seeds 200000–200031, which were excluded from training
and validation. The same 32 held-out layouts are reused across the three runs;
these are not 96 independent layouts. There was no held-out recipe tuning.

Both requested goals and all three instruction conditions have identical initial
RGB/state for each layout, verified by hashes. Colors exchange sides randomly.
Each trial has a 400-step cap. Native success requires three consecutive steps
within 0.04 m XY of the requested cube. Reaching the other cube terminates that
trial as failure; a fixed policy cannot visit both targets to pass both goals.

## Physical evaluation

| Training seed | Correct instruction | Fixed red instruction | Swapped instruction | Correct-goal pairs |
|---|---:|---:|---:|---:|
| 0 | 64/64 | 32/64 | 0/64 | 32/32 |
| 1 | 64/64 | 32/64 | 0/64 | 32/32 |
| 2 | 64/64 | 32/64 | 0/64 | 32/32 |

Fixed and swapped conditions are scored against the requested goal, not the
instruction actually supplied to the model. The expected control behavior is
therefore 50% and 0%, respectively. Both controls score zero successful pairs.
These results support instruction-dependent target selection on this small,
same-distribution reaching task. A finite set of successful layouts cannot
establish universal reliability, language generalization or transfer to new robots.

Runtime: Linux, Python 3.12.16, PyTorch 2.7.1+cu126, MuJoCo 3.3.7,
Gymnasium 1.4.0, NumPy 2.5.4. Training used the server's NVIDIA RTX A6000;
evaluation used CPU inference and EGL rendering. Recorded training-loop times
exclude dataset loading and are not throughput benchmarks.

## Integration checks

- Checkpoint resume reproduces uninterrupted CPU training bit for bit.
- Changed episode bytes, relabelled metadata, split overlap, modified checkpoint
  files, unsupported instructions and incompatible control contracts are rejected.
- The model-process bridge gives the same actions as direct inference.
- The generated workflow ran through a fresh managed robogogogo Gym runtime,
  with normal scene/progress/recording/report artifacts: seed 200000, red goal,
  success in 13 steps. The exporter preserves the venv interpreter path instead
  of resolving its symlink to a base Python without model dependencies.
- The complete `experiment` CLI was also exercised with a four-step CPU training
  smoke run. Its physical success was 0%; this checks execution only.

Reproduce with `make experiment RUN=runs/reproduction DEVICE=cuda`. Raw episodes,
checkpoints, logs and exported local workflows remain in ignored `runs/`; they
are not bundled with this source release. SHA-256 values identify the measured
artifacts, but regenerated ZIP byte hashes may differ due to recorded timestamps.

The next meaningful capability test is a harder task with genuine manipulation,
then an established pretrained policy/fine-tuning backend. This reference result
does not solve the user's original arbitrary plate instruction or Sawyer ToolHang.
