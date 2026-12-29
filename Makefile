.PHONY: setup test lint doctor check e2e schemas
setup:
	uv sync --python 3.11
test:
	uv run pytest
lint:
	uv run ruff check .
doctor:
	uv run natspeak doctor
check:
	uv run natspeak check out/e2e
e2e:
	uv run python scripts/e2e.py
schemas:
	uv run python scripts/export_schemas.py
