UV ?= uv
HPC_ENV ?= .venv-hpc
ROCM_ENV ?= .venv-rocm
PYTHON ?= $(HPC_ENV)/bin/python

.PHONY: setup-hpc setup-rocm test pilot-one playback

setup-hpc:
	$(UV) venv --allow-existing --python 3.11 "$(HPC_ENV)"
	$(UV) pip sync --python "$(HPC_ENV)/bin/python" requirements-hpc.lock

setup-rocm:
	$(UV) venv --allow-existing --python 3.11 "$(ROCM_ENV)"
	$(UV) pip sync --python "$(ROCM_ENV)/bin/python" requirements-rocm.lock

test:
	"$(PYTHON)" -m pytest -q tests/

pilot-one:
	"$(PYTHON)" -m scripts.run_pilot_one

# Multi-model ghost playback demo: downloads its data from the playback-data release, then serves it
playback:
	python3 scripts/dev/playback_serve.py
