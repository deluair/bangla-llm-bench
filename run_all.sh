#!/usr/bin/env bash
# Run every track for every model in models.toml (models in parallel, tracks in sequence per model).
# Needs the API keys in the environment and the claude, codex and agy CLIs logged in.
# usage: ./run_all.sh [model ...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
mkdir -p logs

if [[ $# -gt 0 ]]; then
  models=("$@")
else
  models=()
  while IFS= read -r key; do
    [[ -n "$key" ]] && models+=("$key")
  done < <(uv run python -c 'import tomllib, pathlib; print("\n".join(tomllib.loads(pathlib.Path("models.toml").read_text(encoding="utf-8"))["models"]))')
fi

pids=()
for m in "${models[@]}"; do
  (
    for t in mmlu bnexam belebele mgsm; do
      uv run python bench/run.py "$t" "$m" >> "logs/${m}.log" 2>&1
    done
  ) &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done

uv run python bench/score.py
exit "$failed"
