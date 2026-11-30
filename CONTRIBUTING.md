# Contributing

Use Python 3.11–3.13 and `make setup SETUP_ARGS=--dev`. For sibling checkouts use
`make setup SETUP_ARGS='--dev --sim-source ../robogogogo'`.
Run `make test lint build` before submitting a change. Keep datasets, videos,
checkpoints and logs in ignored `runs/`; contribute recipes and small summaries.
Do not add automated hosting workflows to this repository.

Use upstream-native datasets, configs, trainers and checkpoints when possible.
Training backends must work without importing robogogogo. Environment dynamics,
assets and workbench recording belong in robogogogo. Learning adapters,
processors, checkpoints and controlled experiments belong here. New model
architectures must declare their observation/action contract and supported
language scope. Report physical closed-loop performance separately from action
prediction loss. Keep seed splits at the layout/episode level and include
instruction controls. Never tune on the reported held-out evaluation layouts.

This project uses Apache-2.0. Only contribute code and data you have permission
to distribute. Model and dataset licenses remain separate from the software.
