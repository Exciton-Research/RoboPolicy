# Public datasets and upstream frameworks

robopolicy can inspect and download public datasets independently of robogogogo.
Install `pip install -e '.[hub]'` in a local virtual environment. No simulator
package is included in that extra.

```sh
robopolicy dataset inspect --repo-id lerobot/svla_so100_pickplace
robopolicy dataset download --repo-id lerobot/svla_so100_pickplace \
  --output runs/so100 --max-gb 2
```

Inspection fetches the Hub file inventory and `meta/info.json`, not videos.
Downloads resolve a branch/tag to its immutable Hub commit before fetching,
check the byte budget before creating the destination, and record the upstream
license, feature metadata, selected file sizes and SHA-256 hashes. Set
`--revision <commit>` to reproduce a source, `--metadata-only` to omit training
data, and `--cache-dir` to choose the Hub cache. Existing output directories are
never overwritten. The native LeRobot directory is `<output>/data`; its format
is preserved. `dataset-source.json` is provenance, not a new training-data format.

Video files can contain many episodes. Selecting a few episodes during training
does not necessarily reduce their download size. Download failures leave an
incomplete manifest; use a fresh output directory to retry.

Feature names and dimensions do not prove controller compatibility. For example,
SO-100 joint commands cannot be sent directly to a Panda end-effector controller.
The dataset inspector records available information without inventing action
units, coordinate frames or an environment pairing.

LeRobot public-data training, native robomimic manipulation, and public
checkpoint simulation are available. [LIBERO](libero.md) adds 40-task public
demonstrations with an explicit SmolVLA state/action/camera mapping and separate
simulator asset storage. Established training code and native checkpoint layouts
remain owned by their upstream framework. The ColorReach example remains a small integration regression test.

## Train with LeRobot independently

```sh
make setup-lerobot PYTHON=python3.12 TORCH=cu126
make dataset-download DATASET=runs/so100
make train-upstream DATASET=runs/so100 UPSTREAM_RUN=runs/act-so100
```

This creates `.venv-lerobot`, installs the optional upstream framework, and does
not install robogogogo or a simulator. The recipe is tested on Linux x86_64 with
CUDA; it uses PyAV decoding. For CPU training, select CPU in a custom recipe.
An existing environment can install `requirements-lerobot.txt` instead.
LeRobot 0.7 requires Python 3.12 or 3.13; the standalone Hub helper also supports
Python 3.11.

The `act-so100` recipe uses all 50 public demonstrations: the last 20% of episodes
per task are held out using LeRobot's native split rule. A prepared dataset view
recomputes all numeric policy-feature statistics on **training episodes only**;
RGB uses fixed ImageNet statistics. The downloaded source is never changed. Data
files are hard-linked when possible and copied if the filesystem requires it.
The prepared view remains native LeRobot data, readable without robopolicy.

```sh
.venv-lerobot/bin/robopolicy upstream recipes
.venv-lerobot/bin/robopolicy upstream train --recipe act-so100 \
  --dataset runs/so100 --output runs/another-run --steps 100 --batch-size 4
```

Native configs and logs are retained. `run.json` records completion/failure or
interruption; `split.json` lists train/validation episode IDs and normalization
provenance. `external-checkpoint.json` identifies the native checkpoint and its
file hashes. The checkpoint's `pretrained_model/` contains LeRobot's model,
processors and training configuration, usable directly with upstream tools.
The source download is verified before launching the trainer, and training
prints both native progress and periodic elapsed-time messages. Uploads, remote
jobs and telemetry are disabled by the adapter.

To customize, copy a built-in JSON recipe and pass its filename to `--recipe`.
Set `dataset_repo` to your dataset and edit the native `config` section. The
first adapter supports LeRobot v3 data and pins LeRobot 0.7.0. Large datasets
still need local Parquet/video files; streaming training is not implemented by
this adapter. For model-specific features, use the upstream trainer directly.
Existing training runs are immutable; native resume is available through the
upstream trainer using its saved `train_config.json`.

ACT does not consume language. Loss on held-out SO-100 demonstrations is an
offline prediction measure, not task success, transfer to another robot, or
evidence that a policy follows a newly entered instruction. No simulated SO-100
pairing is advertised by this recipe.

## Recorded validation

The 2026-11-30 server run downloaded 50 public SO-100 demonstrations (470.1 MB),
trained ACT for 1,000 updates on the RTX A6000, and held out 10 complete episodes.
Native validation objective values were 0.1671 at step 200, 0.1194 at 400,
0.0745 at 600, 0.1143 at 800, and 0.1150 at 1000 (see the machine-readable
[validation record](public-data-validation.json) for authoritative values).
This short run demonstrates the training path, not a converged robot policy.
The native ACT VAE objective is not a task-success rate.

The saved checkpoint produced a finite six-joint action through LeRobot's own
loader and inference API with no robopolicy import and no robogogogo installation.
Adapter tests verify that the held-out episode cannot affect fitted numeric
statistics, source mutations stop training, and worker failures leave an explicit
failed run status. Raw data/checkpoints/logs remain in ignored `runs/`.
