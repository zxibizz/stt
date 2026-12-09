.PHONY: check test lint run
check: lint test
lint:
	uv run ruff check .
	uv run ruff format --check .
test:
	uv run pytest -q
# Tests with the real model (downloads ~0.5 GB on first run)
test-model:
	uv run pytest -q -m model
run:
	uv run stt
