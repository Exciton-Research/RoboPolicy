.DEFAULT_GOAL := help
PYTHON ?= python3
VENV_PYTHON ?= .venv/bin/python
TORCH ?= cpu
RUN ?= runs/color-reach-v1
TRAIN_LAYOUTS ?= 256
VALIDATION_LAYOUTS ?= 32
STEPS ?= 20000
LAYOUTS ?= 32
DEVICE ?= auto
CHECKPOINT ?= $(RUN)/train/checkpoints/step-$(shell printf '%07d' $(STEPS))
SETUP_ARGS ?=
UPSTREAM_PYTHON ?= .venv-lerobot/bin/python
DATASET ?= runs/so100
UPSTREAM_RUN ?= runs/act-so100
RECIPE ?= act-so100

.PHONY: help setup setup-lerobot setup-robomimic dataset-inspect dataset-download train-upstream doctor collect train evaluate workflow experiment test lint build
help:
	@echo 'robopolicy: local robot policy learning'
	@echo 'make setup                  Create local .venv (Python 3.11–3.13, CPU)'
	@echo 'make setup TORCH=cu126       Install CUDA PyTorch on Linux x86_64'
	@echo 'make setup-lerobot TORCH=cu126  Independent upstream training environment'
	@echo 'make setup-model-based     Separate native TD-MPC2 CPU learning environment'
	@echo 'make setup-online           Separate native SAC learning environment'
	@echo 'make setup-pi05 TORCH=cu132  Separate current PI05 CUDA training profile'
	@echo 'make setup-robomimic TORCH=cu126  Public manipulation data/native checkpoints'
	@echo 'make dataset-inspect dataset-download  Public SO-100 data; DATASET=...'
	@echo 'make train-upstream          Native ACT training; UPSTREAM_RUN=... RECIPE=...'
	@echo 'make doctor                 Report available runtime'
	@echo 'make collect                Record paired RGB/state/instruction demonstrations'
	@echo 'make train                  Train GoalBC; DEVICE=auto/cpu/cuda'
	@echo 'make evaluate               Fresh held-out layouts + instruction controls'
	@echo 'make workflow               Export a robogogogo workflow for CHECKPOINT=...'
	@echo 'make experiment             Collect/train/evaluate 3 seeds in a fresh RUN directory'
	@echo 'make test lint build        Development checks (setup with SETUP_ARGS=--dev)'
	@echo 'RUN=... chooses an experiment directory; existing runs are never overwritten.'
setup:
	$(PYTHON) scripts/setup.py --torch $(TORCH) $(SETUP_ARGS)
setup-lerobot:
	$(PYTHON) scripts/setup.py --torch $(TORCH) --profile lerobot $(SETUP_ARGS)
setup-robomimic:
	$(PYTHON) scripts/setup.py --torch $(TORCH) --profile robomimic $(SETUP_ARGS)
dataset-inspect:
	$(UPSTREAM_PYTHON) -m robopolicy dataset inspect --repo-id lerobot/svla_so100_pickplace
dataset-download:
	$(UPSTREAM_PYTHON) -m robopolicy dataset download --repo-id lerobot/svla_so100_pickplace --output $(DATASET) --max-gb 2
train-upstream:
	$(UPSTREAM_PYTHON) -m robopolicy upstream train --recipe $(RECIPE) --dataset $(DATASET) --output $(UPSTREAM_RUN)
doctor:
	$(VENV_PYTHON) -m robopolicy doctor
collect:
	$(VENV_PYTHON) -m robopolicy collect --output $(RUN)/data --train-layouts $(TRAIN_LAYOUTS) --validation-layouts $(VALIDATION_LAYOUTS)
train:
	$(VENV_PYTHON) -m robopolicy train --dataset $(RUN)/data --output $(RUN)/train --steps $(STEPS) --device $(DEVICE)
evaluate:
	$(VENV_PYTHON) -m robopolicy evaluate --checkpoint $(CHECKPOINT) --output $(RUN)/evaluation --layouts $(LAYOUTS)
workflow:
	$(VENV_PYTHON) -m robopolicy export-workflow --checkpoint $(CHECKPOINT) --output $(RUN)/workflow.json
experiment:
	$(VENV_PYTHON) -m robopolicy experiment --output $(RUN) --train-layouts $(TRAIN_LAYOUTS) --validation-layouts $(VALIDATION_LAYOUTS) --layouts $(LAYOUTS) --steps $(STEPS) --device $(DEVICE)
test:
	$(VENV_PYTHON) -m pytest -q
lint:
	$(VENV_PYTHON) -m ruff check src tests scripts
	$(VENV_PYTHON) -m ruff format --check src tests scripts
build:
	$(VENV_PYTHON) -m build

.PHONY: setup-pi05
setup-pi05:
	$(PYTHON) scripts/setup.py --profile pi05 --torch "$(TORCH)" $(SETUP_ARGS)

.PHONY: setup-online
setup-online:
	$(PYTHON) scripts/setup.py --profile online --torch cpu $(SETUP_ARGS)

.PHONY: setup-model-based
setup-model-based:
	$(PYTHON) scripts/setup.py --profile model-based --torch cpu $(SETUP_ARGS)
