#!/usr/bin/env bash
# Fast, offline local verification gate (zero network calls, zero paid API usage).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/5] Shell syntax check..."
bash -n run_all.sh scripts/verify.sh

echo "[2/5] Python lint (ruff)..."
uv run ruff check bench tests

echo "[3/5] Unit and artifact tests (pytest)..."
uv run pytest -q

echo "[4/5] Privacy, absolute path, secret, and workflow leak scan..."
uv run python - <<'PY'
import re
import sys
from pathlib import Path

root = Path(".")
skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "logs"}
skip_prefixes = {Path("data/raw"), Path("data/items")}
patterns = [
    ("absolute /Users/ path", re.compile(r"/Users/[A-Za-z0-9_.-]+")),
    ("absolute /home/ path", re.compile(r"/home/[A-Za-z0-9_.-]+")),
    ("personal @gmail.com email", re.compile(r"[A-Za-z0-9._%+-]+@gmail\.com", re.IGNORECASE)),
    ("exposed API key/token", re.compile(r"\b(sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{30,}|xoxb-[0-9A-Za-z-]+)")),
    ("private tailnet hostname", re.compile(r"(?:tail[0-9a-f]+\.ts\.net|\btailscale\b)", re.IGNORECASE)),
    ("private VPS host/IP", re.compile(r"(?:ovh\.us|\b40\.160\.\d+\.\d+)", re.IGNORECASE)),
    ("private fleet hostname", re.compile(r"\b(agentbox[23]?|dulalm[45]|macmini)\b", re.IGNORECASE)),
]

failures: list[str] = []

workflows = root / ".github/workflows"
if workflows.exists() and list(workflows.glob("*.y*ml")):
    failures.append("Found .github/workflows YAML files (local CI policy prohibits billable hosted workflows).")

for path in sorted(root.rglob("*")):
    if path.is_dir() or any(part in skip_dirs for part in path.parts):
        continue
    if any(path == p or p in path.parents for p in skip_prefixes):
        continue
    if path == Path("scripts/verify.sh"):
        continue
    try:
        content = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        continue
    for label, regex in patterns:
        for match in regex.finditer(content):
            failures.append(f"{path}: {label}: {match.group(0)!r}")
            break

if failures:
    print("LEAK SCAN FAILED:", file=sys.stderr)
    for item in failures:
        print(f"  - {item}", file=sys.stderr)
    sys.exit(1)
print("Leak scan passed (0 issues).")
PY

echo "[5/5] README relative link check..."
uv run python - <<'PY'
import re
import sys
from pathlib import Path

readme = Path("README.md").read_text(encoding="utf-8")
# Strip fenced code blocks before checking markdown links.
stripped = re.sub(r"```.*?```", "", readme, flags=re.DOTALL)
links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", stripped)
broken: list[str] = []
for raw in links:
    target = raw.split("#", 1)[0].strip()
    if not target or target.startswith(("http://", "https://", "mailto:")):
        continue
    if not Path(target).exists():
        broken.append(raw)

if broken:
    print("BROKEN README LINKS:", file=sys.stderr)
    for link in broken:
        print(f"  - {link}", file=sys.stderr)
    sys.exit(1)
print(f"README link check passed ({len(links)} links inspected, 0 broken relative targets).")
PY

echo "ALL CHECKS PASSED."
