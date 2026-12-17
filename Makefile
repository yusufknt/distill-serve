.DEFAULT_GOAL := help
UV ?= uv

.PHONY: help setup lint fmt typecheck test check gold eval-dev gen-pilot

help: ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-12s %s\n", $$1, $$2}'

setup: ## Install Python 3.12 + dependencies via uv
	$(UV) sync

lint: ## Ruff lint + format check
	$(UV) run ruff check .
	$(UV) run ruff format --check .

fmt: ## Auto-format and fix lint
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

typecheck: ## mypy --strict
	$(UV) run mypy

test: ## Tests (no network)
	$(UV) run pytest

check: lint typecheck test ## Everything; must pass before every commit

gold: ## Validate gold sets and print composition
	$(UV) run dserve gold-stats

eval-dev: ## Gemini baseline on the dev split (needs credentials)
	$(UV) run dserve eval --system gemini --split dev

gen-pilot: ## 50 synthetic examples to inspect before a full run
	$(UV) run dserve gen --n 50 --name pilot
