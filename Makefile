.PHONY: install test lint data stats train serve up down check

PY ?= python3.12
VENV := .venv
BIN := $(VENV)/bin

install:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[dev]"

test:
	$(BIN)/pytest

lint:
	$(BIN)/ruff check src tests

check: lint test

data: stats

stats:
	$(BIN)/mulesight simulate --out data/raw/dev --seed 0
	$(BIN)/mulesight ingest --csv data/raw/dev/transactions.csv --patterns data/raw/dev/patterns.txt --out data/parquet/dev
	$(BIN)/mulesight split --parquet data/parquet/dev/transactions.parquet --out data/splits/dev
	$(BIN)/mulesight stats --splits data/splits/dev/splits.parquet --out docs/week1-split-stats.md

train:
	$(BIN)/mulesight train --out artifacts/run

serve:
	$(BIN)/mulesight serve --artifacts artifacts/run --db artifacts/mulesight.db --port 8000

up:
	docker compose -f infra/docker-compose.yml up -d

down:
	docker compose -f infra/docker-compose.yml down
