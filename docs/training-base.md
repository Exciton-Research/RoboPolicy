# Robot policy training base

robopolicy is a training base for several kinds of robot policies. VLA
(vision-language-action) is one model family within that scope. A robot with a
fixed task can also learn from state and action demonstrations, camera images,
or offline experience with rewards. Keep those input and learning differences
explicit when choosing a recipe.

For interaction learning without demonstrations, use the separate
[online SAC/HER path](online-learning.md). It uses native simulator rewards,
privileged state, resumable replay/optimizer state and independent evaluation.

## Available paths

Run `robopolicy policies` to inspect the catalog without importing a simulator or
native training framework.

| Recipe | Learning / inputs | Native backend | Evaluation and deployment |
|---|---|---|---|
| `bc-mlp-lift` | Feed-forward behavior cloning / privileged robot + object state | robomimic 0.5.0 | Native Lift evaluation; portable release and verified robogogogo binding |
| `bc-rnn-lift` | Recurrent behavior cloning / privileged robot + object state | robomimic 0.5.0 | Existing trained Lift baseline; same release route |
| `iql-lift` | IQL offline reinforcement learning / privileged state, native rewards and terminal flags | robomimic 0.5.0 | Native Lift evaluation; same release route; no improved-return claim |
| `act-so100` | Action chunking imitation / RGB + robot state | LeRobot 0.7.0 | Native inference and held-out prediction; no verified simulator binding |
| `diffusion-so100` | Diffusion imitation / RGB + robot state | LeRobot 0.7.0 | Native inference and held-out prediction; no verified simulator binding |
| `smolvla-libero` | Multi-task pretrained VLA adaptation / RGB + state + task text | LeRobot 0.7.0 + VLA; separate LIBERO extra for simulation | Native held-out prediction; pinned public checkpoint simulation via [LIBERO](libero.md) |
| `smolvla-so100` | Pretrained VLA fine-tuning / RGB + robot state + task text | LeRobot 0.7.0 + optional VLA dependencies | Native held-out prediction and portable assets; no verified simulator binding |
| `goalbc-color-reach` | Bounded language-conditioned BC / RGB + state + instruction tokens | robopolicy reference model | Paired physical ColorReach evaluation; exactly two known instructions |

The first five recipes do not consume language. SmolVLA consumes task text. Task text in a dataset does not
make a policy language-conditioned. GoalBC is a small reference example, not a
pretrained VLA. SmolVLA pretrained adaptation is available through a pinned public-model path;
see [public data and reproduction](public-reproduction.md). Broader controlled VLA
evaluation remains future work. Online SAC/HER has its own qualified native path. An upstream framework offering an architecture does not establish
that robopolicy has validated its training, processors, evaluation and export.

The native backends retain their own algorithm implementations:
[robomimic algorithms](https://robomimic.github.io/docs/introduction/implemented_algorithms.html)
and [LeRobot policies and training](https://huggingface.co/docs/lerobot/main/en/cheat-sheet).
Use the [recorded checks](training-base-validation.json) for the scope of this
expansion, and the existing [Lift](robomimic.md) and [ACT](public-data.md) records
for the earlier, longer runs. Two updates check execution, not task competence.

For inference-time context versus parameter updates and the proposed rule-learning
study, see [context and adaptation](context-adaptation.md). These are separate
claims from accepting task text in a training recipe.

## Train through one entry point

Install the appropriate independent native environment with `make setup-robomimic`
or `make setup-lerobot` (Python 3.12+); see their guides for dataset download
commands. Rerun setup for an older LeRobot environment to add the diffusion extra.
These profiles install robopolicy too, so the backend Python can run the CLI directly:

```sh
.venv-robomimic/bin/python -m robopolicy policies
.venv-robomimic/bin/python -m robopolicy train \
  --recipe bc-mlp-lift --dataset runs/lift-ph --output runs/bc-mlp-lift \
  --steps 1000 --batch-size 100 --seed 0 --device auto

.venv-lerobot/bin/python -m robopolicy train \
  --recipe diffusion-so100 --dataset runs/so100 --output runs/diffusion-so100 \
  --steps 1000 --batch-size 8 --seed 0 --device auto
```

Alternatively pass `--python .venv-lerobot/bin/python` or the robomimic interpreter
from another robopolicy installation. Add `--dry-run` to verify source hashes,
recipe structure, dataset identity and initialization-release hashes and print
the request without creating an output directory or starting a worker. It does
not import the backend, test GPU availability, validate native configuration or
guarantee sufficient memory. Explicit `--device cuda` fails if CUDA is unavailable
in the selected backend; `auto` selects CUDA when available and CPU otherwise.
CPU is suitable for small checks; full vision training can be expensive.

`--recipe path/to/recipe.json` accepts the same JSON contract as the built-in
recipes. Preserve native observation/action semantics and episode splits when
adapting a recipe to another robot. robomimic step counts must be multiples of the
configured epoch step count (short checks use one shorter epoch). Offline RL
requires aligned finite native rewards and binary terminal flags; missing rewards
are an error. The Lift recipe uses successful demonstrations, so it cannot by
itself establish the benefit of offline RL over BC.

`robopolicy upstream train` remains an alias for native recipe training. Omitting
`--recipe` from `robopolicy train` retains the original GoalBC defaults; explicitly
selecting `goalbc-color-reach` does the same. GoalBC's `--learning-rate`,
`--checkpoint-every` and `--resume` are specific to that reference trainer.
Configure equivalent native options in recipe JSON. Native `--init-release` loads
verified weights into a fresh optimizer; it is not training-state resume.

## Data, provenance and outputs

Keep native datasets in `runs/` or a chosen external data directory, accompanied
by `dataset-source.json`; do not commit datasets, environments, weights or logs.
[Data formats](data-formats.md) documents each artifact and storage location. The
same shared SDK formats remain the contract for robogogogo import; training does
not introduce a competing package or cloud storage format.

Each native run writes an immutable output directory containing:

- `request.json`: recipe, recipe SHA256, overrides, verified source identity and
  training source identity. The source digest covers relative package `.py` and
  recipe `.json` contents; it is not a hash of dependency binaries or the OS.
- `upstream-config.json`: effective native parameters after overrides, including
  actual device and seed. A fixed seed does not guarantee identical results
  across devices or nondeterministic native operations.
- `split.json`: disjoint train/validation episode IDs; LeRobot numeric
  normalization is fitted on training episodes only.
- `train.log`, `run.json`, `result.json`: native logs, completion/failure state,
  and actual seed/device. Interrupted or failed runs remain inspectable.
- `external-checkpoint.json` and native checkpoint files: hashes, backend version,
  observation/action context, initialization lineage and training provenance.

Native workers now check their actual RoboPolicy source against the request,
then verify the recipe, raw manifest and all dataset files before training and
before publishing checkpoint metadata. Extra files cannot silently join the
training view. A changed input leaves a failed run and inspectable native files.
`training_verification` in new checkpoint metadata records worker/runtime identity
and the verified inventory; inference releases preserve that record. Requests may
carry a local `source_manifest` path; portable provenance carries its hash.

The training source record includes a content digest plus Git revision and dirty
state when running from a checkout. An installed wheel retains the content
digest even without Git metadata. Releases preserve these fields and print them
in their cards. Historical runs without a captured revision stay labeled as such.

## Evaluate before deployment

For a Lift artifact, use native evaluation on fresh reset seeds:

```sh
.venv-robomimic/bin/python -m robopolicy upstream evaluate \
  --artifact runs/bc-mlp-lift --output runs/bc-mlp-lift-evaluation \
  --seeds 300000 300001 --steps 400 --device cpu
```

Then use `release prepare` with the checkpoint-bound evidence and `release package`
with the SDK extra to export a verified robogogogo package. See [publishing](publishing.md).
BC and IQL use their native inference networks and the existing explicit Lift
controller contract. ACT, diffusion and SmolVLA exports remain unpaired until a simulator
and controller mapping is verified; use native LeRobot inference meanwhile.
Offline prediction objectives, short training checks, physical task success and
instruction-following evidence are separate measurements. Compare algorithms
only with a shared task, observation access, data split and evaluation protocol.
