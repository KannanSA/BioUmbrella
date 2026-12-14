# Research use only. Run from the repository root.
PYTHON ?= python3
CONFIG ?= config/liver_transplant.yaml

.PHONY: help test smoke liver fetch-catalog run web

help:
	@echo "Bio Umbrella is for research use only."
	@echo "  make test            pytest"
	@echo "  make smoke           GSE89632 NASH vs steatosis"
	@echo "  make liver           GSE277334 rejection workflow"
	@echo "  make fetch-catalog   download the public GEO catalog (no multi-GB RAW archives)"

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) -m bioumbrella run --config config/smoke_gse89632.yaml

liver:
	$(PYTHON) -m bioumbrella run --config config/liver_transplant.yaml

fetch-catalog:
	$(PYTHON) -m bioumbrella fetch --config config/datasets.yaml

run:
	$(PYTHON) -m bioumbrella run --config $(CONFIG)

web:
	$(PYTHON) -m bioumbrella.cloudapp
