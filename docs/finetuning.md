# Fine-tune a downloaded Hugging Face release

Use separate local environments for LeRobot and robomimic as described in the
[public data](public-data.md) and [manipulation](robomimic.md) guides. Neither
training environment requires robogogogo. No model uploads happen during training.

After fetching a published release with `robopolicy release fetch`, use:

```sh
.venv-robomimic/bin/python -m robopolicy upstream train \
  --recipe bc-rnn-lift --dataset runs/lift-ph --output runs/lift-finetune \
  --init-release models/lift --steps 1000

.venv-lerobot/bin/python -m robopolicy upstream train \
  --recipe act-so100 --dataset runs/so100 --output runs/act-finetune \
  --init-release models/act --steps 1000
```

Replace `models/lift` or `models/act` with the downloaded release directory.
These commands require a real published Hub repository or an already prepared
local release. The project's initial bundles are prepared locally; they have not
yet been uploaded because the development server has no Hugging Face login.

`--init-release` verifies every release file and backend version before launching
the trainer. Native robot/controller, architecture, observation and action
semantics must agree. LeRobot retains its native saved policy/processors and
fits numeric normalization to the new training episodes. Robomimic loads verified
safetensors through a locally generated native checkpoint, without restoring
optimizer state. Both paths use a fresh optimizer and a new output directory.

To use another compatible public dataset, copy a built-in recipe JSON, change its
`dataset_repo`, then pass that file as `--recipe`. Matching vector dimensions
alone is insufficient: joint names, native controller, robot and feature meaning
must match. No automatic conversion between embodiments is provided.

`request.json`, `run.json` and `external-checkpoint.json` record the parent model
version, release SHA and weights SHA. A new portable release carries that lineage
without the original machine's local paths. Evaluate the new checkpoint before
publishing it; the parent's score does not apply to the fine-tuned model.

Validation on the development RTX A6000: both native trainers loaded the actual
prepared releases, ran two update steps on their public datasets, and saved
changed tensors. This checks initialization and serialization, not improved
task performance. See [the validation record](finetuning-validation.json).
