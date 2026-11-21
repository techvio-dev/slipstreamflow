UV ?= uv
HPC_ENV ?= .venv-hpc
PYTHON ?= $(HPC_ENV)/bin/python

.PHONY: setup-hpc test pilot-one

setup-hpc:
	$(UV) venv --allow-existing --python 3.11 "$(HPC_ENV)"
	$(UV) pip sync --python "$(HPC_ENV)/bin/python" requirements-hpc.lock

test:
	"$(PYTHON)" -m pytest -q tests/

pilot-one:
	"$(PYTHON)" -m scripts.run_pilot_one
