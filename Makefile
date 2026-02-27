# Syntax
#
# <target>: [dep targets] [## docstring]
# <target>: [dep targets] \
# 	... \
# 	[## multilined]

all: help

.PHONY: help
help: ## prints this message
	@echo "Usage: make [target] [args...]"
	@printf "\nAvailable targets:\n"
	@awk ' \
		BEGIN { FS = ":.*?## " } \
		/^[a-zA-Z0-9_\/\.-]+:/ { \
			target = $$1; \
			gsub(/[ :\\].*/, "", target); \
			desc = ""; \
			if ($$0 ~ /## /) { \
				desc = $$0; \
				sub(/.*## /, "", desc); \
			} else { \
				while ($$0 ~ /\\$$/) { \
					if (getline <= 0) break; \
					if ($$0 ~ /[ \t]*## /) { \
						desc = $$0; \
						sub(/^[ \t]*## /, "", desc); \
						break; \
					} \
				} \
			} \
			if (desc) printf "  \033[36m%-15s\033[0m %s\n", target, desc; \
		} \
	' $(MAKEFILE_LIST)

.PHONY: sync
sync: ## match local environment with lockfile [SYNC_ARGS=]
	uv sync $(SYNC_ARGS)

.PHONY: reap
reap: sync ## reap old requirements.txt
	@echo "reaping"
	@find . -type d -name '*venv*' -prune -o -type f -name 'requirements.*' -exec rm -f {} \;

.PHONY: gen
gen: reap ## generate reqirements.txt [ARGS=]
	@echo "generating main"
	@uv export --no-hashes --quiet --no-dev \
		--format requirements.txt --output-file requirements.txt \
		$(ARGS)
	@echo "generating all(no-dev)"
	@uv export --no-hashes --quiet --no-dev --all-groups \
		--format requirements.txt --output-file requirements.all_nodev.txt \
		$(ARGS)
	@python3 -c "import tomllib; f = open('pyproject.toml', 'rb'); data = tomllib.load(f); groups = data.get('dependency-groups', {}).keys(); f.close(); print('\n'.join(groups))" \
		| while read -r group; do \
			if [ -n "$$group" ]; then \
				echo "generating for requirements.$$group.txt"; \
				uv export --no-hashes --quiet --only-group "$$group" --format requirements.txt --output-file "requirements.$$group.txt" $(ARGS); \
			fi \
		done


.PHONY: _lint
_lint: sync
	uv run $(UV_ARGS) ruff check $(ARGS)
.PHONY: lint
lint: ## look for code smells [ARGS=, UV_ARGS=]
	@$(MAKE) _lint ARGS="$(ARGS) --fix"
.PHONY: lint/ci
lint/ci:
	@$(MAKE) _lint UV_ARGS="--frozen"


.PHONY: fmt
fmt: sync ## look for formatting issues [ARGS=, UV_ARGS=]
	uv run $(UV_ARGS) ruff format $(ARGS)
.PHONY: fmt/ci
fmt/ci: sync
	@$(MAKE) fmt ARGS="$(ARGS) --check" UV_ARGS="--frozen"


.PHONY: test
test: sync \
	## run tests [ARGS=, UV_ARGS=]
	uv run $(UV_ARGS) pytest -s $(ARGS) .
.PHONY: test/ci
test/ci:
	@$(MAKE) test ARGS="$(ARGS) -v" UV_ARGS="--frozen"

.PHONY: bench
bench: sync \
	## run benchmarks [ARGS=, UV_ARGS=]
	uv run $(UV_ARGS) pytest -s --run-benchmarks $(ARGS) .


.PHONY: clean
clean: ## remove build/run artifacts
	find . -name __pycache__ -type d -print0 | xargs -0 rm -rf;
	rm -rf dist perf_predict.egg-info .ruff_cache .pytest_cache
