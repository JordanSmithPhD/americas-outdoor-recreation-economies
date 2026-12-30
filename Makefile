.PHONY: reproduce reproduce-retune figures test lint ingest

reproduce:
	uv sync --frozen
	uv run python -m src.reproduce

reproduce-retune:
	uv sync --frozen
	uv run python -m src.reproduce --retune

figures:
	uv sync --frozen
	uv run python -m src.reproduce --skip-modeling

test:
	uv sync --frozen --extra dev
	uv run pytest
	uv run ruff check src tests

lint:
	uv sync --frozen --extra dev
	uv run ruff check src tests

ingest:
	uv sync --frozen
	uv run python -m src.ingest_all
