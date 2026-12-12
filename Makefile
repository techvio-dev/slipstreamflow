UV ?= uv
HPC_ENV ?= .venv-hpc
ROCM_ENV ?= .venv-rocm
PYTHON ?= $(HPC_ENV)/bin/python

.PHONY: setup-hpc setup-rocm test pilot-one playback report slides

setup-hpc:
	$(UV) venv --allow-existing --python 3.11 "$(HPC_ENV)"
	$(UV) pip sync --python "$(HPC_ENV)/bin/python" requirements-hpc.lock

setup-rocm:
	$(UV) venv --allow-existing --python 3.11 "$(ROCM_ENV)"
	$(UV) pip sync --python "$(ROCM_ENV)/bin/python" requirements-rocm.lock

test:
	"$(PYTHON)" -m pytest -q tests/

pilot-one:
	"$(PYTHON)" -m scripts.ingest_and_build --stage pilot-one

# Multi-model 3D ghost playback demo (downloads data from the playback-data release, then serves it)
playback:
	python3 scripts/demo/playback_serve.py

# Compile docs/report/report.tex into docs/report/SlipstreamFlow_report.pdf
report:
	python3 docs/report/build.py

# Compile docs/presentation/slides.tex into docs/presentation/SlipstreamFlow_slides.pdf
slides:
	python3 docs/presentation/build.py
