#!/usr/bin/env bash
# Run every track for every model in models.toml (models in parallel, tracks in sequence per model).
# Needs the API keys in the environment and the claude, codex and agy CLIs logged in.
# usage: ./run_all.sh [model ...]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
mkdir -p logs

if [[ $# -gt 0 ]]; then
  models=()
  while IFS= read -r key; do
    [[ -n "$key" ]] && models+=("$key")
  done < <(uv run python - "$@" <<'PY'
import pathlib, sys, tomllib
roster = tomllib.loads(pathlib.Path("models.toml").read_text(encoding="utf-8"))["models"]
unknown = [m for m in sys.argv[1:] if m not in roster]
if unknown:
    sys.exit(f"Unknown model key(s): {', '.join(unknown)}. Valid keys: {', '.join(roster)}")
for m in dict.fromkeys(sys.argv[1:]):
    print(m)
PY
  )
else
  models=()
  while IFS= read -r key; do
    [[ -n "$key" ]] && models+=("$key")
  done < <(uv run python -c 'import tomllib, pathlib; print("\n".join(tomllib.loads(pathlib.Path("models.toml").read_text(encoding="utf-8"))["models"]))')
fi

if [[ ${#models[@]} -eq 0 ]]; then
  echo "No models to run." >&2
  exit 1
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
