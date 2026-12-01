# Public data, pretrained VLA fine-tuning and result reproduction

robopolicy can now download pinned public models, fine-tune SmolVLA on native
public robot demonstrations, and re-evaluate public checkpoints in PushT and
LIBERO. All validation runs locally. No Hub upload is automatic.

## Public datasets we can use

| Dataset | Availability / license | What it supports here |
|---|---|---|
| [SO-100 pick-and-place](https://huggingface.co/datasets/lerobot/svla_so100_pickplace) | Public, Apache-2.0; 50 real-robot demonstration episodes | ACT, diffusion, pretrained SmolVLA; 40 train / 10 held-out episodes |
| [LIBERO](libero.md) | Public, Apache-2.0; 1,693 demonstrations / 273,465 frames across 40 tasks | Multi-task SmolVLA adaptation; separate pinned released-policy simulator evaluation |
| [PushT](https://huggingface.co/datasets/lerobot/pusht) | Public, MIT; 206 demonstrations / 25,650 frames | A small public visuomotor benchmark; pinned v3 data download is about 7.7 MB |
| [robomimic Lift](https://robomimic.github.io/docs/datasets/robomimic_v0.1.html) | Public native data; our downloaded mirror records Apache-2.0 metadata | State-based BC / BC-RNN / IQL; 180 train / 20 held-out demonstrations; privileged object state |

`robopolicy dataset inspect --repo-id ...` reports current revision, size,
features and license metadata. Download with an explicit `--revision` and
`--max-gb` to preserve a bounded source with file hashes. The data and model
licenses are separate. A recorded Hub license is provenance, not a guarantee
about every future dataset revision or third-party mirror.

The [validation record](public-reproduction-validation.json) records the exact
revisions used here. The existing Lift result is a small integration result;
it was not a reproduction of a paper's training protocol. PushT provides an
independent published checkpoint and an executable public evaluation protocol.

The separate [LIBERO guide](libero.md) and [validation record](libero-validation.json)
cover the newer multi-task pipeline milestone. They distinguish its released
checkpoint evaluation from its two-update training check.

## Measured checkpoint re-evaluation

| Run | Successes / 500 | Success rate | Mean maximum normalized reward |
|---|---|---|---|
| Published checkpoint reference | 327 | 65.4% | 0.95513 |
| Our initial run, TF32 disabled | 305 | 61.0% | 0.93973 |
| Our repeat, published TF32 setting enabled | 297 | 59.4% | 0.93702 |

We have **not reproduced the published score**. The repeat's Wilson 95% interval
is 55.04%–63.62%; it is not an equivalence test. We found the math-mode mismatch
by inspecting the [historical evaluator](https://github.com/huggingface/lerobot/blob/3c0a209f9fac4d2a57617e686a7f2a2309144ba2/lerobot/scripts/eval.py#L418-L420),
which explicitly enables TF32. The CLI now defaults to that setting; use
`--no-tf32` to run the initial variant. Both full runs are retained, without
selecting the higher score as the reproduction result. Matching TF32 alone did
not close the gap. Different library versions, hardware and stochastic inference
remain possible contributors; this experiment does not isolate their effects.

The SmolVLA pilot completed 200 updates with batch size 4 and a native held-out
flow-matching objective of 0.1587 on a capped eight-sample validation set.
It produces a portable native inference release. This is a bounded adaptation
check, not the full training budget or a robot task-success result. Exact
versions, hashes, settings and per-seed outcomes are in the validation record.

## Install the optional native components

```sh
make setup-lerobot PYTHON=python3.12 TORCH=cu126 SETUP_ARGS='--vla --benchmarks'
```

This extends the independent `.venv-lerobot` environment with SmolVLA and PushT.
Use `TORCH=cpu` for CPU installation; GPU is practical for these larger runs.
The validated recipe uses a single data-loading process. A four-worker trial on
this host stalled before its first batch; it is not shipped as the default.
An existing environment can install `python -m pip install -e '.[vla,benchmarks]'`.
The `hub` extra alone suffices to inspect and download models and datasets;
it does not install the simulator or VLA libraries.

## Download a pinned pretrained model and its assets

```sh
.venv-lerobot/bin/python -m robopolicy model download \
  --repo-id lerobot/smolvla_base \
  --revision 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6 \
  --output runs/pretrained/smolvla-base --max-gb 1.1

.venv-lerobot/bin/python -m robopolicy model download \
  --repo-id HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad \
  --assets-only --output runs/pretrained/smolvlm-assets --max-gb 0.1
```

The base checkpoint is about 907 MB. The second command fetches roughly 4.9 MB of
tokenizer and configuration assets, excluding separate VLM weights and ONNX
variants: the SmolVLA checkpoint already contains the learned backbone tensors.
Each directory contains `pretrained-source.json` and selected native files under
`data/`. The source manifest records the exact revision, license, byte budget and
file hashes. Downloads are immutable, and an interrupted download stays marked
incomplete. The current downloader supports single-file safetensors checkpoints
and root-level data assets; it excludes repository Python and pickle weights.

Training rechecks those hashes and recipe pins, builds a derived local initial
model, and binds the tokenizer/VLM config to the verified assets. It preserves
the original download. There is no hidden download of an unpinned VLM backbone.

## Fine-tune the pretrained VLA

Download the [SO-100 dataset](public-data.md) or use an existing completed download:

```sh
.venv-lerobot/bin/python -m robopolicy dataset download \
  --repo-id lerobot/svla_so100_pickplace \
  --revision 728583b5eaf9e739a7f119e2def466fa1d552402 \
  --output runs/public-data/so100 --max-gb 1

.venv-lerobot/bin/python -m robopolicy train \
  --recipe smolvla-so100 --dataset runs/public-data/so100 \
  --pretrained runs/pretrained/smolvla-base \
  --model-assets runs/pretrained/smolvlm-assets \
  --output runs/vla/my-smolvla --steps 20000 --batch-size 8 --seed 0 --device cuda
```

Add `--dry-run` for source and recipe preflight without starting a worker. The
recipe maps top/wrist cameras to the pretrained camera1/camera2 inputs. It trains
the action expert and state projection, with the pretrained vision/language
backbone frozen. Task strings pass through the tokenizer. Numeric normalization
uses training episodes only; native processors and checkpoints are retained.

The [official SmolVLA guide](https://huggingface.co/docs/lerobot/main/smolvla)
uses 20,000 updates with batch size 64 as an example fine-tuning budget. Our
recipe uses batch size 8 to fit a smaller development setup. A shorter adaptation
run, a different batch size and a held-out data split are explicit deviations;
they do not reproduce the published physical success result. Native schedulers
may scale warmup/decay for short runs; `upstream-config.json` and native logs
record the requested configuration and actual scheduler behavior.

The backend writes `offline-validation.json` when the final training step includes
native held-out evaluation. It binds the final model hash to the native objective
logged to four decimal places. If validation occurred only at an earlier step,
no final-checkpoint evidence is generated. Do not treat a lower offline objective
as proof of task completion or correct language following.

## Portable native inference

Use `release prepare --evidence <run>/offline-validation.json` to export the
trained checkpoint, native processors, saved tokenizer and pinned VLM config
assets. The release remains **unpaired** with a robogogogo runtime adapter. It is
available for native inference; robogogogo package conversion still requires a
verified simulation binding.

```python
from robopolicy.lerobot_backend import load_lerobot_policy

policy, preprocess, postprocess = load_lerobot_policy(
    "models/my-smolvla-release", device="cuda"
)
# frame is a native dataset frame containing cameras, state and task text.
batch = preprocess(frame)
# Run under torch.inference_mode() during deployment.
action = postprocess(policy.select_action(batch))
```

The helper resolves bundled assets from the artifact's current location, so it
also works after moving a release and with Hub access disabled. Task-text token
changes and action sensitivity are mechanism checks. A single-task dataset
cannot establish broad instruction following; this needs a controlled
multi-instruction task protocol and physical or verified simulated evaluation.

## Re-evaluate a published result

[LeRobot's released Diffusion PushT checkpoint](https://huggingface.co/lerobot/diffusion_pusht/blob/046fc281b07dcb97b191aaf3d48b457347f3dabe/README.md)
reports 327/500 successes (65.4%) and mean maximum normalized reward 0.95513 on
seeds 1000–1499, batch size 50, with a 300-step horizon. The repository includes
the individual published outcomes in `eval_info.json`.

```sh
.venv-lerobot/bin/python -m robopolicy dataset download \
  --repo-id lerobot/pusht --revision 7628202a2180972f291ba1bc6723834921e72c19 \
  --output runs/public-data/pusht --max-gb 0.1

.venv-lerobot/bin/python -m robopolicy model download \
  --repo-id lerobot/diffusion_pusht \
  --revision 046fc281b07dcb97b191aaf3d48b457347f3dabe \
  --output runs/pretrained/diffusion-pusht --max-gb 1.2

.venv-lerobot/bin/python -m robopolicy reproduce \
  --benchmark diffusion-pusht --model runs/pretrained/diffusion-pusht \
  --output runs/reproductions/diffusion-pusht \
  --episodes 500 --batch-size 50 --seed 1000 --device cuda
```

Re-evaluation needs the checkpoint and public simulator, not the training data.
The dataset command establishes the public data route for subsequent training.
A smaller `--episodes`/`--batch-size` is an execution check; the result records
whether the published counts and starting seed match. The adapter runs native
LeRobot evaluation, records native versions, raw result hashes, per-seed outcomes,
a success confidence interval and differences from the reference.

Use the native `is_success` flag. PushT's reward is geometric coverage divided
by 0.95 and clipped to [0,1]; comparing normalized reward to 0.95 overcounts
successes. The environment succeeds when geometric coverage exceeds 0.95.
The raw reference outcomes agree with the reported 327/500 successes.

This is **released-checkpoint re-evaluation**, not a replay of the original
175,000-update selected checkpoint's training. We use the migrated checkpoint
with LeRobot 0.7.0, installed physics dependencies, FP32 tensor storage, and TF32 matmul/convolution enabled to match the historical
evaluator. The original card names an older LeRobot revision. Runtime,
floating-point and physics differences can change outcomes even with matching
seeds and sample counts. Report the measured result and deviations; do not label
statistical agreement as bit-for-bit reproduction or full training reproduction.

Source, weights, prepared data, optimizer state, logs and videos stay in ignored
`runs/`. Commit only code, recipes, docs and small validation records.

Native workers keep scratch files under each run's `tmp/`, with persistent logs
in the run directory. An unavailable live console destination does not stop the
worker pipe from being drained. Failed experimental runs remain recorded and
never supply a completed model score.

A stricter historical replay needs the original LeRobot revision and its
legacy checkpoint snapshot (`84a7c23178445c6bbf7e1a884ff497017910f653`),
as described in the pinned model card, with original dependency versions.
That older environment and the original training run have not been replayed.
