.PHONY: setup test lint eval eval-live serve clean

PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip
PYTEST ?= .venv/bin/pytest

setup:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"

test:
	$(PYTEST) -v

lint:
	.venv/bin/ruff check src eval app tests

eval:
	$(PYTHON) -m eval.run_eval --mode mock

eval-live:
	$(PYTHON) -m eval.run_eval --mode gemini

serve:
	.venv/bin/uvicorn app.api:app --reload --port 8004

clean:
	rm -rf artifacts/*.json artifacts/*.jsonl .pytest_cache .ruff_cache
