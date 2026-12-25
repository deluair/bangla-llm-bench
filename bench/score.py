"""Score every model on every track; write results/scores.csv and results/leaderboard.md."""

import csv
import json
import math
import random
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRACKS = {"mmlu": "MMLU", "belebele": "Belebele", "mgsm": "MGSM", "bnexam": "BD exams"}
PAIRED = ["mmlu", "belebele", "mgsm"]
BATCH = {"mmlu": 15, "bnexam": 15, "belebele": 8, "mgsm": 10}
SCORE_COLS = [
    "task", "model", "size", "route", "n", "en", "bn", "gap", "gap_lo", "gap_hi",
    "re_asked", "unanswered", "bn_en_prompt_tokens", "api_cost_usd",
]


def load_roster(root: Path = ROOT) -> dict[str, dict]:
    return tomllib.loads((root / "models.toml").read_text(encoding="utf-8"))["models"]


def load_items(task: str, root: Path = ROOT) -> dict[str, dict]:
    with open(root / f"data/items/{task}.jsonl", encoding="utf-8") as f:
        return {it["id"]: it for it in map(json.loads, f)}


def correct(it: dict, pred) -> int:
    if pred is None:
        return 0
    if it["type"] == "num":
        try:
            val = float(pred)
        except (TypeError, ValueError):
            return 0
        return int(math.isfinite(val) and abs(val - it["answer"]) < 1e-6)
    return int(pred == it["answer"])


def finished(r: dict) -> bool:
    """A batch is final once its single re-asks ran; an errored batch only if every item not answered
    in the batch has a single re-ask answer or an HTTP 400 provider refusal (e.g. content filter)."""
    if "single" not in r:
        return False
    if not r.get("error"):
        return True
    ids = [str(i) for i in r.get("ids", [])]
    if not ids:
        return False
    batch_ans = r.get("answers_batch") or {}
    single = r["single"]
    for item_id in ids:
        if item_id in batch_ans:
            continue
        entry = single.get(item_id)
        if not entry:
            return False
        if entry.get("answer") is None and "HTTPError 400" not in (entry.get("error") or ""):
            return False
    return True


def load_run(task: str, key: str, root: Path = ROOT):
    """Aggregate raw batch records for one (task, model) pair."""
    got: dict[str, dict] = {}
    ptok: dict[str, int] = {}
    cost = 0.0
    single = 0
    done: dict[str, int] = {}
    for f in sorted((root / "results/raw" / task / key).glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        if finished(r):
            done[r["lang"]] = done.get(r["lang"], 0) + 1
        got.setdefault(r["lang"], {}).update(r.get("answers") or {})
        single += sum(
            1 for k, v in r.get("single", {}).items()
            if v.get("answer") is not None and k not in r.get("answers_batch", {})
        )
        u = r.get("usage") or {}
        ptok[r["lang"]] = ptok.get(r["lang"], 0) + (u.get("prompt_tokens") or 0)
        cost += u.get("cost") or r.get("cost_usd") or 0
    return got, ptok, cost, single, done


def bootstrap(diffs: list[int | float], reps: int = 5000, seed: int = 0) -> tuple[float, float]:
    if not diffs:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps)]


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def score_all(root: Path = ROOT, tracks: dict[str, str] = TRACKS) -> tuple[list[dict], list[str]]:
    """Score every completed (task, model) run and return (rows, incomplete_messages)."""
    roster = load_roster(root)
    rows: list[dict] = []
    incomplete: list[str] = []
    for task in tracks:
        items = load_items(task, root=root)
        n = len(items)
        if not n:
            continue
        langs = sorted(next(iter(items.values()))["langs"])
        need = -(-n // BATCH[task])
        for key, cfg in roster.items():
            if not (root / "results/raw" / task / key).exists():
                continue
            got, ptok, cost, single, done = load_run(task, key, root=root)
            if any(done.get(lang, 0) < need for lang in langs):
                counts = " ".join(f"{lang}={done.get(lang, 0)}/{need} batches" for lang in langs)
                incomplete.append(f"incomplete: {task} {key} {counts}")
                continue
            ok = {lang: {i: correct(it, got.get(lang, {}).get(i)) for i, it in items.items()} for lang in langs}
            unanswered = sum(1 for lang in langs for i in items if got.get(lang, {}).get(i) is None)
            row = {
                "task": task,
                "model": key,
                "size": cfg["size"],
                "route": cfg.get("cli") or cfg["provider"],
                "n": n,
                "bn": sum(ok["bn"].values()) / n,
                "re_asked": single,
                "unanswered": unanswered,
                "api_cost_usd": round(cost, 4),
            }
            if "en" in ok:
                row["en"] = sum(ok["en"].values()) / n
                row["gap"] = row["bn"] - row["en"]
                row["gap_lo"], row["gap_hi"] = bootstrap([ok["bn"][i] - ok["en"][i] for i in items])
                if ptok.get("en"):
                    row["bn_en_prompt_tokens"] = ptok["bn"] / ptok["en"]
            rows.append(row)
    return rows, incomplete


def format_leaderboard(
    rows: list[dict], tracks: dict[str, str] = TRACKS, paired: list[str] = PAIRED
) -> tuple[str, int, int]:
    """Build the markdown leaderboard table for models complete on all tracks."""
    by: dict[str, dict[str, dict]] = {}
    for r in rows:
        by.setdefault(r["model"], {})[r["task"]] = r
    complete = {m: t for m, t in by.items() if all(k in t for k in tracks)}
    lines = [
        "| Rank | Model | Size | Bangla score | "
        + " | ".join(f"{tracks[t]} en | {tracks[t]} bn | gap" for t in paired)
        + " | BD exams bn | Mean gap |",
        "|" + "---|" * (4 + 3 * len(paired) + 2),
    ]
    order = sorted(complete, key=lambda m: -sum(complete[m][t]["bn"] for t in tracks))
    for rank, m in enumerate(order, 1):
        t = complete[m]
        score = sum(t[k]["bn"] for k in tracks) / len(tracks)
        gaps = sum(t[k]["gap"] for k in paired) / len(paired)
        cells = [f"{pct(t[k]['en'])} | {pct(t[k]['bn'])} | {100 * t[k]['gap']:+.1f}" for k in paired]
        lines.append(
            f"| {rank} | {m} | {t['mmlu']['size']} | **{pct(score)}** | "
            + " | ".join(cells)
            + f" | {pct(t['bnexam']['bn'])} | {100 * gaps:+.1f} |"
        )
    return "\n".join(lines) + "\n", len(complete), len(by) - len(complete)


def write_outputs(rows: list[dict], root: Path = ROOT) -> tuple[str, int, int]:
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "scores.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(SCORE_COLS)
        for r in rows:
            writer.writerow(
                [
                    "" if r.get(c) is None else (f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c]))
                    for c in SCORE_COLS
                ]
            )
    table, n_complete, n_partial = format_leaderboard(rows)
    (results_dir / "leaderboard.md").write_text(table, encoding="utf-8")
    return table, n_complete, n_partial


def main() -> None:
    rows, incomplete = score_all()
    for msg in incomplete:
        print(msg)
    table, n_complete, n_partial = write_outputs(rows)
    print(table.rstrip("\n"))
    print(f"\n{n_complete} models complete on all tracks; {n_partial} partial")


if __name__ == "__main__":
    main()
