.PHONY: help install install-train data test lint format analyse predict clean

PYTHON ?= python
DATA_URL := https://www.doc.ic.ac.uk/~bglocker/teaching/mli/rsna-small.zip

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[1m%-14s\033[0m %s\n", $$1, $$2}'

install:  ## install the package and the analysis dependencies
	$(PYTHON) -m pip install -e ".[dev]"

install-train:  ## also install torch and the training stack
	$(PYTHON) -m pip install -e ".[train,dev]"

data:  ## download and unpack the dataset (~285 MB)
	mkdir -p data
	curl -L -o rsna-small.zip $(DATA_URL)
	unzip -q rsna-small.zip -d data
	rm rsna-small.zip

test:  ## run the test suite
	$(PYTHON) -m pytest

lint:  ## check style
	$(PYTHON) -m ruff check src analysis tests

format:  ## apply safe style fixes
	$(PYTHON) -m ruff check --fix src analysis tests

analyse:  ## run every analysis, skipping those whose inputs are missing
	$(PYTHON) -m mammo.cli analyse

predict:  ## score the test set with the promoted checkpoint
	$(PYTHON) -m mammo.cli predict

clean:  ## remove caches and build artefacts
	rm -rf build dist .pytest_cache .ruff_cache **/__pycache__ src/*.egg-info
