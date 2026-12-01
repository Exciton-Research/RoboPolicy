# LIBERO: multi-task language-conditioned robot training and evaluation

LIBERO adds an explicit data-to-training path and native simulator evaluation to
robopolicy. The pinned public dataset has 1,693 demonstrations, 273,465 frames and
40 tasks (approximately 1.94 GB). It preserves LeRobot v3 metadata, Parquet and
MP4 files. Each frame has an 8-value robot state, a 7-value action and two RGB
views; task indices resolve to natural-language instructions in native metadata.
The images `observation.images.image` and `observation.images.image2` map to
SmolVLA `camera1` and `camera2`.

| Field | Shape | Native simulator interpretation |
|---|---|---|
| `observation.state` | 8 | End-effector XYZ, axis-angle rotation XYZ, left/right gripper joint positions |
| `action` | 7 | Relative end-effector XYZ/axis-angle commands and gripper command, using native controller scaling |
| `observation.images.image` | 256×256×3 RGB | External agent view → `camera1` |
| `observation.images.image2` | 256×256×3 RGB | Wrist view → `camera2` |
| `task_index` | 1 | Instruction lookup in `meta/tasks.parquet` |
| `episode_index`, `frame_index`, `timestamp` | 1 each | Native episode/frame alignment and timing |

The source uses placeholder state/action feature names. The semantics above come
from the pinned simulator adapter; the files retain their original names. The
training view recovers missing episode task labels from frame task IDs and the
instruction table, records hashes of the derived metadata, and preserves the
verified download. Neither action values nor camera order are guessed.

Use a separate Linux Python 3.12/3.13 LeRobot environment with NVIDIA EGL:

```sh
python3.12 scripts/setup.py --profile lerobot --torch cu126 --libero
```

This pins LeRobot 0.7.0, hf-libero 0.1.5 and MuJoCo 3.8.1. Keep robomimic's
robosuite/MuJoCo environment separate. No system drivers are installed.

Download immutable public data and model assets, with size limits:

```sh
.venv-lerobot/bin/python -m robopolicy dataset download \
  --repo-id lerobot/libero --revision a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4 \
  --output runs/public-data/libero --max-gb 2.1
.venv-lerobot/bin/python -m robopolicy model download \
  --repo-id lerobot/smolvla_libero --revision 1611e7bf8e0769ca05e39c7604fdee32a96dd82d \
  --output runs/pretrained/smolvla-libero --max-gb 1
.venv-lerobot/bin/python -m robopolicy model download \
  --repo-id HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad --assets-only \
  --output runs/pretrained/smolvlm-assets --max-gb .01
.venv-lerobot/bin/python -m robopolicy assets download --benchmark libero \
  --output runs/simulator-assets/libero --max-gb .6
```

Simulator meshes/textures are separate from demonstrations. `assets inspect`
shows the pinned inventory before downloading it. The asset manifest is
`robopolicy-simulator-assets-v1`, stored as `simulator-assets.json`, with runtime
files in `data/`. Its source revision, byte budget and local SHA-256 inventory
are recorded. Asset repository license metadata is absent; this manifest records
that absence rather than assigning a license.

Evaluate the released LIBERO-trained checkpoint:

```sh
.venv-lerobot/bin/python -m robopolicy reproduce --benchmark smolvla-libero \
  --model runs/pretrained/smolvla-libero \
  --model-assets runs/pretrained/smolvlm-assets \
  --sim-assets runs/simulator-assets/libero \
  --suite libero_spatial --episodes 2 --batch-size 2 --seed 1000 \
  --output runs/reproductions/libero-spatial
```

`--episodes` means episodes **per task**. Omit `--task-ids` to evaluate all ten
suite tasks; use `--task-ids 0` for an initial check. Other supported suites are
`libero_object`, `libero_goal` and `libero_10`. Defaults are ten episodes per task
and one simulator at a time. Outputs are immutable; choose a new directory to
repeat. `--dry-run` verifies inputs and prints the request without creating a run.

The evaluator uses upstream success flags, hard resets, native fixed initial
states, relative end-effector actions, 20 Hz control and 256×256 camera images.
Native preprocessing rotates both cameras by 180 degrees. It executes ten actions
per model prediction. Full step caps are 280 (spatial/object), 300 (goal), and
520 (LIBERO-10). Dataset metadata declares 10 fps; this is preserved and does
not replace the native simulator's 20 Hz control setting.

The worker configures run-local simulator paths before import, checks installed
initial-state files against hf-libero package hashes, and converts numerical
states with restricted PyTorch loading to pickle-free NumPy arrays. Native
simulation then requires those arrays. The version-bound bootstrap supplies
verified local assets to hf-libero's asset cache, avoiding its implicit unpinned
download. Policy/tokenizer loading also runs offline against verified files.

`request.json` records pins, file hashes, code identity and requested settings.
`evaluation.json` records per-task instructions and successes, per-episode flags,
aggregate rate, Wilson interval, simulator asset and task-definition hashes,
initial-state hashes and dependency versions. Native logs, results and videos
remain in the run directory. Fixed-state bank selection follows the native batch
reset order; framework seeds are also recorded and are not state-bank indices.

Train an adaptation from **SmolVLA base**, using the same public demonstration
format (download the pinned base model as in [public reproduction](public-reproduction.md)):

```sh
.venv-lerobot/bin/python -m robopolicy train --recipe smolvla-libero \
  --dataset runs/public-data/libero --pretrained runs/pretrained/smolvla-base \
  --model-assets runs/pretrained/smolvlm-assets --device cuda \
  --output runs/libero/adaptation
```

The recipe derives state/action dimensions from the dataset instead of carrying
SO-100 dimensions into LIBERO. It retains the pretrained model's padded 32-value
architecture, freezes vision features and trains the action expert/state adapter.
It splits episodes per task and computes numeric normalization from training
episodes only. Held-out prediction measures this adaptation; base pretraining
may already contain related examples. A short two-update check validates the
pipeline and cannot establish robot task competence.

Native LIBERO evaluation currently targets the pinned released checkpoint.
Evaluation of a newly adapted checkpoint and a robogogogo runtime binding are
subsequent integrations. The SDK's existing package/release contracts are
unchanged; a native dataset or simulator-assets folder is not an installable
workbench policy package.

This is released-checkpoint reevaluation, not reproduction of its training.
The public SmolVLA LIBERO model card supplies no numerical reference score.
One suite with two episodes per task is an integration milestone, not the full
four-suite 400-episode evaluation or a controlled instruction-following study.

Sources: [LeRobot LIBERO integration](https://huggingface.co/docs/lerobot/libero),
[public dataset](https://huggingface.co/datasets/lerobot/libero),
[public checkpoint](https://huggingface.co/lerobot/smolvla_libero),
[simulator implementation](https://github.com/huggingface/LIBERO).

## Measured integration milestone

The [checked validation record](libero-validation.json) contains the exact pins,
hashes, task instructions and episode outcomes. On an NVIDIA RTX A6000, the
released SmolVLA LIBERO checkpoint succeeded in **18 of 20 episodes (90%)** over
all ten LIBERO-Spatial tasks, two episodes per task, seeds 1000–1001 and full
280-step caps. Nine tasks succeeded twice; task 5 failed twice. The descriptive
Wilson 95% interval is 69.9%–97.2%. All twenty rollout videos remain under
`runs/libero/spatial-milestone/native-evaluation/videos/`; their hashes are in
the record. This limited evaluation does not establish a published-score match.

A separate adaptation from SmolVLA base completed **two updates**, batch size 2,
seed 0, with 1,340 training and 353 held-out episodes across all 40 tasks. Its
native capped four-sample flow-matching validation loss was **2.4038** (logged to
four decimal places). The model exported to the existing portable release
format and reloaded offline, predicting finite `[1, 7]` actions on held-out
episode 307. The simulator score above belongs to the released public policy;
the two-update adaptation has no measured task-success score.

Artifacts are stored in `runs/libero/training-pilot-v3`,
`runs/libero/releases/smolvla-libero-pilot` and
`runs/libero/spatial-milestone`. Raw data, weights and videos are ignored by Git.
Local validation passed 66 core tests and 29 native format/benchmark tests;
the core environment skipped two PyArrow tests, which passed in the native
LeRobot environment. Ruff, dependency checking, wheel/sdist builds and fresh
wheel recipe/CLI discovery also passed. No GitHub Actions are required.
