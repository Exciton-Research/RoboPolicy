# Adapt π0.5 and run it in RoboGoGoGo

RoboPolicy fine-tunes the action expert of the public `lerobot/pi05-libero`
checkpoint through LeRobot 0.7.0. RoboGoGoGo executes the resulting release in
native LIBERO using the shared `pi05-libero-v1` binding. Training, simulation
and their evidence remain separate. This path does not establish generalization,
RSI or improvement over the published model.

## Separate runtime and pinned inputs

Use Linux, Python 3.12, a compatible NVIDIA driver and a GPU with enough memory.
The qualified workstation has an RTX A6000 with 48 GB. This profile uses Torch
2.14.1 / torchvision 0.29.1 with CUDA 13.2, Transformers 5.22.2 and LeRobot 0.7.0.
Existing robomimic and LeRobot environments are preserved.

```sh
make setup-pi05 PYTHON=python3.12 TORCH=cu132
.venv-pi05/bin/robopolicy dataset download \
  --repo-id lerobot/libero --revision a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4 \
  --output runs/datasets/libero --max-gb 3
.venv-pi05/bin/robopolicy model download \
  --repo-id lerobot/pi05-libero --revision 9ba5431256f4136a01c224ab0307b0d3035cc92c \
  --output runs/pretrained/pi05-libero --max-gb 12
.venv-pi05/bin/robopolicy model pi05-tokenizer --output runs/pretrained/pi05-tokenizer
```

The tokenizer command fetches the checksum-pinned public OpenPI SentencePiece
asset, converts it to a portable fast tokenizer and checks native token parity.
It retains Gemma terms and the prohibited-use policy. Runtime inference reads
local tokenizer assets; it does not require a gated tokenizer download.
Input manifests and file hashes are checked at training boundaries.

## Train and export

```sh
.venv-pi05/bin/robopolicy train --recipe pi05-libero \
  --dataset runs/datasets/libero --pretrained runs/pretrained/pi05-libero \
  --model-assets runs/pretrained/pi05-tokenizer \
  --output runs/pi05-adaptation --steps 200 --batch-size 2 --seed 0 --device cuda
.venv-pi05/bin/robopolicy release prepare \
  --artifact runs/pi05-adaptation --evidence runs/pi05-adaptation/offline-validation.json \
  --output runs/releases/pi05-libero/0.1.0 --model-id pi05-libero \
  --version 0.1.0 --license gemma
.venv-pi05/bin/robopolicy release package \
  --release runs/releases/pi05-libero/0.1.0 \
  --output runs/pi05-libero.zip --id example/pi05-libero --archive
```

Use fresh output directories. The 200-update command is the integration
qualification budget; the recipe defaults to 2,000 updates. Neither budget
implies improved task success. The VLM is frozen; 693,422,112 action-expert
parameters are learnable out of 4,143,404,816 total parameters. Episode splits
and numeric normalization exclude held-out episodes from training statistics.
The native held-out objective is sampled and capped, not a full-dataset score.

The compatibility loader constructs the upstream architecture and requires strict
loading of every saved tensor after native conversion. A loading error cannot
silently substitute randomly initialized weights. Native optimizer/RNG state
remains in the training checkpoint; an inference release is not a resume archive.

The prepared release preserves weight, processor, environment and tokenizer
identities. Gemma terms, notice and prohibited-use text travel with exported
weights; the application code's Apache-2.0 license does not relicense the model.
An offline loss cannot be exported as simulation evidence with `--evaluation`.

## Open in RoboGoGoGo

Use RoboGoGoGo 0.21.0+ and SDK 0.7.1+. In sibling source checkouts, open
**Models → Trained locally**, select the prepared π0.5 release and choose
**Open in workbench** or **Run simulation**. Releases under
`../robopolicy/runs/releases/<model>/<version>/` are discovered automatically.
For another machine, install the exported ZIP through **Packages** and open its
workflow. Large model packages require a suitable import/storage budget.

The consumer installs its separate `pi05-lerobot` GPU runtime on first run. It
requires no RoboPolicy installation. Initial download, weight verification and
model loading can take several minutes; browsing metadata does not load weights.
Execution rechecks the complete release inventory and refuses changed weights.

The binding fixes Panda EEF state, seven native controls, two 256 × 256 cameras,
20 Hz control and the LIBERO action convention. Choose a supported LIBERO task
and its actual instruction. Equal vector lengths do not make another robot or
controller compatible. The starter uses a 280-step cap, seed 0 and ten settling
steps. Inspect native success, errors and camera recordings after each run.

## Qualification scope

The local qualification completed 200 native updates at batch size two, using
1,340 training and 353 held-out episodes from the pinned 40-task dataset.
At update 200 the capped native held-out objective was approximately 0.0598.
This is adaptation of an already trained multi-task checkpoint, not pretraining
reproduction or evidence that fine-tuning improves it. A task/seed comparison
against the frozen public parent remains necessary for an improvement claim.


The prepared release was discovered through RoboGoGoGo's local Models library
and executed in a fresh managed consumer runtime with no RoboPolicy dependency.
Both native tasks used seed 0 and a 280-step cap:

| Task | Native success | Recorded steps |
|---|---|---:|
| LIBERO Spatial 0 | Yes | 74 |
| LIBERO Spatial 1 | Yes | 113 |

Every archived frame passed episode validation; the initial, middle and final
frames from both cameras were also decoded. The direct tensor comparison found
all 604 VLM tensors unchanged after native key/dtype conversion and 208 changed
action-expert tensors. [Exact identities and scoped evidence](pi05-libero-validation.json).
The two tasks belong to the existing training/model distribution. Multiple seeds,
a matched frozen-parent comparison and held-out tasks remain necessary research
checks. Cold verification and loading took minutes on this machine.
