# Context learning, fine-tuning and skill acquisition

RoboPolicy trains native policies and exports exact checkpoints with evaluation
provenance. Its [Panda Lift reference](reference-experiment.md) is a complete
imitation-learning-to-simulation path. It uses robot/object state and does not
interpret language. Existing training recipes do not automatically become
in-context learners by receiving another instruction or a demonstration video.

| Change | What it means | What to evaluate |
|---|---|---|
| New text/video context with frozen weights | Inference-time conditioning, if the policy/harness implements that input | Rule-conditioned native outcomes; context identity and model/tool budget |
| Episode-local working memory | Feedback retained within one attempt | State/feedback access and its effect; reset memory between frozen evaluation episodes |
| Cross-episode memory | Experience retained across attempts without necessarily changing weights | Practice budget, memory initialization and held-out transfer |
| Fine-tuning a checkpoint | Parameters change using a declared dataset/recipe | Frozen parent/child comparison with data, checkpoint and environment identities |
| Acquiring a missing physical skill | New interactions or teacher labels produce a usable capability | All attempts, reset/teacher access, full-task outcomes and acquisition cost |

These categories can be combined, but their evidence is not interchangeable.
The optional GoalBC ColorReach model accepts exactly two known instructions; it
is a bounded instruction-following example, not a video rule learner. SmolVLA
consuming task text does not by itself establish in-context learning of unseen
rules. See the [training-base scope](training-base.md).

## A proposed study inspired by ICLWorld

The [paper and pinned source review](https://github.com/RoboGoGoGo/robogogogo-papers/tree/main/research/robot-rsi/iclworld-2026-12-02) proposes separating a
rule interpreter from compatible physical skills. First freeze both and compare
text, video and no-context input on a new task with a rule-specific evaluator.
Then freeze the interpreter while updating only the physical skills through
bounded experience. Compare parent and updated releases on the same held-out
scenes and rule contexts in RoboGoGoGo.

This study is not implemented as a RoboPolicy recipe. The ICLWorld metadata and
videos are not a verified drop-in LeRobot/robomimic training dataset. Preserve
source videos, context selection, any execution-collected actions, teacher
privileges and successful/failed attempts separately. Do not infer action labels
or data provenance from a benchmark's filename or public availability.

Use existing [dataset and output conventions](data-formats.md) and
[release evidence](publishing.md). A native model release does not implicitly
package an interpreter, demonstration memory or private rule evaluator; any
future extension needs an explicit consumer and a versioned compatibility test.

The current [fresh evaluation/export path](reference-experiment.md) provides
checkpoint identity and replay plumbing. It does not supply a new arbitrary-rule
checker. Native task success stays bound to the original task unless a new,
independently tested task/evaluator is introduced. Simulated outcomes do not
establish physical-hardware validation.

A retained skill gain is policy improvement. Claiming an improved learning
procedure additionally requires later acquisition comparisons against a matched
fixed improver, counting source search and all adaptation costs. No such result
is claimed by these documentation changes.
