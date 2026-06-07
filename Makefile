PYTHON ?= python

.PHONY: install test lint format typecheck compile clean

install:
	$(PYTHON) -m pip install -e '.[dev,model]'

test:
	pytest -q

lint:
	ruff check src tests

format:
	ruff format src tests
	ruff check --fix src tests

typecheck:
	mypy src

compile:
	$(PYTHON) -m compileall -q src tests

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
