.PHONY: test lint format demo-data demo demo-llm

test:
	uv run pytest

lint:
	uv run ruff check src tests
	uv run ruff format --check src tests

format:
	uv run ruff format src tests
	uv run ruff check --fix src tests

demo-data:
	uv run trib demo-data

demo:
	uv run trib demo

demo-llm:
	@if [ -z "$$ANTHROPIC_API_KEY" ]; then echo "ANTHROPIC_API_KEY not set"; exit 1; fi
	uv run trib demo --llm --max-llm-calls 200
