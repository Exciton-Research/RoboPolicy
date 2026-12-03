# RoboPolicy quality and focus audit — 3 December 2026

RoboPolicy is the learning and release component: verified native data → training
or adaptation → exact checkpoints → independent evaluation → inference releases.
RoboGoGoGo owns execution, recordings and fresh simulation. The SDK owns portable
schemas and immutable identities. These responsibilities support the robot
RSI/general-intelligence mission without making infrastructure or a task-specific
checkpoint evidence of generalization.

The audit kept all existing recipes, public datasets, experiments, checkpoints
and installed environments. It changed validation, status handling, provenance
and documentation. No training algorithm or portable package kind was replaced.

## Corrected findings

| Finding | Effect | Correction |
|---|---|---|
| Launch-time code identity was copied into worker outputs | Another interpreter could execute different RoboPolicy code while reporting the launcher's identity | Native workers compare actual source/package identity with the request before training and before publishing checkpoint metadata |
| File verification covered listed files without checking the full training view | Extra Parquet/video/metadata files could enter a LeRobot view; a robomimic filename could name an unverified file | Reject uninventoried files and dataset directory aliases; require the selected robomimic file in the inventory; keep Hub cache separate |
| Inputs were not rechecked after native training | A source change during training could still be presented as verified | Recheck code, recipe, manifest and file hashes before checkpoint metadata publication; preserve failed native outputs |
| A zero process exit could complete a run with an incomplete result | Supervisors could advertise failed/running result payloads as completed | Require `result.json` to report completion before marking the run completed |
| Duplicate episode IDs were silently collapsed during split construction | Conflicting metadata could change the held-out split | Require distinct nonnegative integer episode IDs and selected indices |
| Reference-trainer exceptions left `run.json` marked running | Failed/interrupted runs were hard to distinguish and recover | Record terminal status, completed optimizer steps, last complete checkpoint, error and elapsed time |
| Resume read training files without requiring them in the verified inventory | Untracked optimizer/trainer state could affect continuation | Require inventoried and hashed trainer/optimizer files; validate resume before reserving the new output directory |
| Nonfinite gradients could reach an optimizer update | A bad update could reach an intermediate checkpoint | Reject nonfinite gradient norms before the optimizer step |
| The Wilson interval used known outcomes while the primary rate used all trials | With unknown outcomes, the rate and interval had different denominators | Use requested trials for the primary interval and label the known-outcome interval separately |
| README emphasized the optional reference example and linked a private workspace | Main training paths and public ownership were less clear | Lead with native training/evaluation/release exchange; retain the complete ColorReach guide separately |

## Verification

[Machine-readable evidence](quality-audit-validation.json) records the exact scope.
The core suite passed **101 tests**, with four environment-dependent skips.
Separate native-framework runs covered both native-training tests and both
PyArrow tests. Lint, formatting and isolated wheel/sdist checks also passed:

- Core regression and failure-injection tests cover changed code/data/recipes,
  unlisted files, invalid split indices, false completion, checkpoint integrity
  and CPU resume that exactly matches uninterrupted model tensors.
- Native robomimic checks train a fresh two-update checkpoint, then deliberately
  change a separate copied dataset after training. Publication is blocked, its
  native weights remain inspectable, and the original dataset stays unchanged.
- ACT checks use the existing LeRobot environment and a copied SO-100 dataset.
  A short recipe explicitly evaluates the final step so evidence is bound to
  the final weights. Two updates and a capped objective check execution; they
  do not establish task competence.
- Fresh native evaluation and workbench package exchange retain the same seeds,
  budgets, checkpoint/environment binding, native outcomes and recordings. The
  existing trained Lift reference succeeded in 2/2 trials (45 and 50 steps);
  the new two-update execution check failed both 8-step trials as expected.
  RoboGoGoGo reproduced all four outcomes and step counts. Browser checks passed
  package links, first/middle/last frame seeking and advancing playback without
  JavaScript errors. These small checks are not a benchmark score.
- Native framework formats, the shared SDK contracts and the existing inference
  loaders remain usable. Historical artifacts without new verification metadata
  stay readable and are not retroactively relabeled as verified new training.

The full [ColorReach guide](color-reach.md), [training base](training-base.md),
[reference Lift experiment](reference-experiment.md) and
[formats/storage reference](data-formats.md) retain the detailed workflows.

## Dependency findings remain open

The installed base environment was checked with `pip-audit`. Its setuptools
**78.1.0** has three distinct returned advisory IDs. A separate query of the
normalized **Torch 2.7.1** release returned ten distinct IDs. Native CUDA-local
Torch/TorchVision distributions and local project packages were skipped by the
installed-package advisory service; the base-release query covers that reporting
gap for the framework versions. It does not inspect the CUDA binaries themselves.
Duplicate/aliased advisory entries are not counted as distinct CVEs.

These findings are an open release issue. Native profiles couple Torch,
TorchVision, codecs and simulator versions; replacing one dependency without
qualification can break training, inference or replay. This round changed no runtime
dependency pins or installed environments. The isolated build-tool minimum is
now setuptools 84.1.0, covering the fix versions returned by this advisory check.
Patched runtime replacements require separate qualification and explicit
migration, preserving current experiments.

Passing these functional checks is not a security clearance. Optional transitive
stacks, additional hardware and physical deployment need their own assessment.

## Remaining boundaries

Native resume is framework-specific. RoboPolicy's `--init-release` loads parent
weights into a new optimizer; GoalBC's `--resume` restores its verified training
state. A common CLI does not make those operations interchangeable.

Worker checks run at the training boundaries. They do not lock the dataset or
installed dependency binaries against concurrent external writes. Keep source
snapshots immutable. Abrupt process/machine loss can still leave a last-written
running status; complete atomic checkpoints and native files remain available
for explicit recovery into a fresh run.

The qualified recipes cover specific observations, robots and datasets. ACT and
SO-100 releases do not acquire a simulator binding from their vector dimensions.
Online RL, general cross-robot adaptation and an improved learning procedure
remain research work with separate evidence requirements.
