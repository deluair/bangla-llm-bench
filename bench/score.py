"""Score every model on every track; write results/scores.csv and results/leaderboard.md.

usage: uv run python bench/score.py [--diagnostics]
"""

import argparse
import csv
import json
import math
import os
import sys
import tempfile
import tomllib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import run  # noqa: E402
from bench.stats import (  # noqa: E402
    bootstrap_ci,
    cluster_bootstrap_ci,
    holm_bonferroni,
    mcnemar_exact_p,
    paired_contingency,
    stratified_bootstrap_ci,
)

TRACKS = {"mmlu": "MMLU", "belebele": "Belebele", "mgsm": "MGSM", "bnexam": "BD exams"}
PAIRED = ["mmlu", "belebele", "mgsm"]
BATCH = {"mmlu": 15, "bnexam": 15, "belebele": 8, "mgsm": 10}
SCORE_COLS = [
    "task", "model", "size", "route", "n", "en", "bn", "gap", "gap_lo", "gap_hi",
    "en_only", "bn_only", "mcnemar_p", "re_asked", "unanswered",
    "bn_en_prompt_tokens", "api_cost_usd",
]

# Standard Hendrycks et al. (2021) MMLU four-domain taxonomy across all 57 subjects.
MMLU_DOMAINS: dict[str, str] = {
    "abstract_algebra": "STEM", "anatomy": "STEM", "astronomy": "STEM",
    "college_biology": "STEM", "college_chemistry": "STEM", "college_computer_science": "STEM",
    "college_mathematics": "STEM", "college_physics": "STEM", "computer_security": "STEM",
    "conceptual_physics": "STEM", "electrical_engineering": "STEM", "elementary_mathematics": "STEM",
    "high_school_biology": "STEM", "high_school_chemistry": "STEM", "high_school_computer_science": "STEM",
    "high_school_mathematics": "STEM", "high_school_physics": "STEM", "high_school_statistics": "STEM",
    "machine_learning": "STEM",
    "formal_logic": "Humanities", "high_school_european_history": "Humanities",
    "high_school_us_history": "Humanities", "high_school_world_history": "Humanities",
    "international_law": "Humanities", "jurisprudence": "Humanities", "logical_fallacies": "Humanities",
    "moral_disputes": "Humanities", "moral_scenarios": "Humanities", "philosophy": "Humanities",
    "prehistory": "Humanities", "professional_law": "Humanities", "world_religions": "Humanities",
    "econometrics": "Social Sciences", "high_school_geography": "Social Sciences",
    "high_school_government_and_politics": "Social Sciences", "high_school_macroeconomics": "Social Sciences",
    "high_school_microeconomics": "Social Sciences", "high_school_psychology": "Social Sciences",
    "human_sexuality": "Social Sciences", "professional_psychology": "Social Sciences",
    "public_relations": "Social Sciences", "security_studies": "Social Sciences",
    "sociology": "Social Sciences", "us_foreign_policy": "Social Sciences",
    "business_ethics": "Other", "clinical_knowledge": "Other", "college_medicine": "Other",
    "global_facts": "Other", "human_aging": "Other", "management": "Other",
    "marketing": "Other", "medical_genetics": "Other", "miscellaneous": "Other",
    "nutrition": "Other", "professional_accounting": "Other", "professional_medicine": "Other",
    "virology": "Other",
}


def bootstrap(diffs: list[int | float], reps: int = 5000, seed: int = 0) -> tuple[float, float]:
    """Backward-compatible alias for i.i.d. paired percentile bootstrap 95% CI."""
    return bootstrap_ci(diffs, reps=reps, seed=seed)


def load_roster(root: Path = ROOT) -> dict[str, dict]:
    return tomllib.loads((root / "models.toml").read_text(encoding="utf-8"))["models"]


def load_items(task: str, root: Path = ROOT) -> dict[str, dict]:
    path = root / f"data/items/{task}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Item file not found: {path}. Run 'uv run python bench/prepare.py' first."
        )
    with open(path, encoding="utf-8") as f:
        return {it["id"]: it for it in (json.loads(line) for line in f if line.strip())}


def correct(it: dict, pred) -> int:
    if pred is None or isinstance(pred, bool):
        return 0
    if it["type"] == "num":
        try:
            val = float(pred)
            ans = float(it["answer"])
        except (TypeError, ValueError):
            return 0
        return int(math.isfinite(val) and math.isfinite(ans) and abs(val - ans) < 1e-6)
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


def _finite_cost(raw) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) and val >= 0.0 else None


def _record_cost(rec: dict) -> float | None:
    """Sum recorded batch and single re-ask costs; return None if the provider reports no cost fields."""
    total = 0.0
    reported = False
    u = rec.get("usage") or {}
    c = _finite_cost(u.get("cost"))
    if c is None:
        c = _finite_cost(rec.get("cost_usd"))
    if c is not None:
        total += c
        reported = True
    for entry in (rec.get("single") or {}).values():
        if not isinstance(entry, dict):
            continue
        su = entry.get("usage") or {}
        sc = _finite_cost(su.get("cost"))
        if sc is None:
            sc = _finite_cost(entry.get("cost_usd"))
        if sc is not None:
            total += sc
            reported = True
    return total if reported else None


def _batch_key(rec: dict, path: Path) -> int | str:
    raw = rec.get("batch", path.stem.rsplit("_", 1)[-1])
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    try:
        return int(str(raw))
    except ValueError:
        return str(raw)


def load_run(task: str, key: str, root: Path = ROOT):
    """Aggregate raw batch records for one (task, model) pair.

    Prompt tokens are paired strictly by batch index where both languages recorded positive
    OpenAI-compatible `prompt_tokens` (agentic CLI routes report `input_tokens` dominated by
    CLI system prompts/caches and are intentionally excluded from `bn_en_prompt_tokens`).
    API costs include both batch calls and single re-asks, returning None when unreported.
    """
    got: dict[str, dict] = {}
    ptok_by_batch: dict[int | str, dict[str, int]] = {}
    cost_total = 0.0
    cost_reported = False
    single = 0
    done_batches: dict[str, set[int | str]] = defaultdict(set)
    for f in sorted((root / "results/raw" / task / key).glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        lang = r["lang"]
        batch_id = _batch_key(r, f)
        if finished(r):
            done_batches[lang].add(batch_id)
        answers = r.get("answers")
        if isinstance(answers, dict):
            got.setdefault(lang, {}).update(answers)
        batch_answers = r.get("answers_batch")
        if not isinstance(batch_answers, dict):
            batch_answers = {}
        single += sum(
            1 for k, v in (r.get("single") or {}).items()
            if isinstance(v, dict) and v.get("answer") is not None and k not in batch_answers
        )
        u = r.get("usage")
        pt_raw = u.get("prompt_tokens") if isinstance(u, dict) else None
        if isinstance(pt_raw, (int, float)) and not isinstance(pt_raw, bool) and math.isfinite(pt_raw) and pt_raw > 0:
            ptok_by_batch.setdefault(batch_id, {})[lang] = pt_raw
        rec_cost = _record_cost(r)
        if rec_cost is not None:
            cost_total += rec_cost
            cost_reported = True
    matched_en = sum(b["en"] for b in ptok_by_batch.values() if b.get("en", 0) > 0 and b.get("bn", 0) > 0)
    matched_bn = sum(b["bn"] for b in ptok_by_batch.values() if b.get("en", 0) > 0 and b.get("bn", 0) > 0)
    ptok = {"en": matched_en, "bn": matched_bn} if matched_en > 0 else {}
    done = {lang: len(ids) for lang, ids in done_batches.items()}
    return got, ptok, (cost_total if cost_reported else None), single, done


def design_gap_ci(items: dict[str, dict], ok_en: dict[str, int], ok_bn: dict[str, int]) -> tuple[float, float]:
    """Compute design-aware paired 95% bootstrap CI for (bn - en).

    - Stratified within `meta.subject` when items are stratified across multiple subjects (MMLU).
    - Cluster-resampled by passage `link` when multiple items share a passage (Belebele).
    - i.i.d. paired bootstrap otherwise (MGSM).
    """
    item_ids = list(items)
    if not item_ids:
        return 0.0, 0.0
    if all(isinstance(it.get("meta"), dict) and it["meta"].get("subject") for it in items.values()):
        by_subject: dict[str, list[int]] = defaultdict(list)
        for i in item_ids:
            by_subject[items[i]["meta"]["subject"]].append(ok_bn[i] - ok_en[i])
        if len(by_subject) > 1:
            return stratified_bootstrap_ci([by_subject[s] for s in sorted(by_subject)])
    if all(isinstance(it.get("source_key"), str) and ":" in it["source_key"] for it in items.values()):
        by_passage: dict[str, list[int]] = defaultdict(list)
        for i in item_ids:
            passage = items[i]["source_key"].split(":", 1)[1]
            by_passage[passage].append(ok_bn[i] - ok_en[i])
        if len(by_passage) < len(items):
            return cluster_bootstrap_ci([by_passage[p] for p in sorted(by_passage)])
    return bootstrap_ci([ok_bn[i] - ok_en[i] for i in item_ids])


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
            row: dict = {
                "task": task,
                "model": key,
                "size": cfg["size"],
                "route": cfg.get("cli") or cfg["provider"],
                "n": n,
                "bn": sum(ok["bn"].values()) / n,
                "re_asked": single,
                "unanswered": unanswered,
                "api_cost_usd": round(cost, 4) if cost is not None else None,
            }
            if "en" in ok:
                row["en"] = sum(ok["en"].values()) / n
                row["gap"] = row["bn"] - row["en"]
                row["gap_lo"], row["gap_hi"] = design_gap_ci(items, ok["en"], ok["bn"])
                _, n10, n01, _ = paired_contingency(
                    [ok["en"][i] for i in items],
                    [ok["bn"][i] for i in items],
                )
                row["en_only"] = n10
                row["bn_only"] = n01
                row["mcnemar_p"] = mcnemar_exact_p(n10, n01)
                if ptok.get("en"):
                    row["bn_en_prompt_tokens"] = ptok["bn"] / ptok["en"]
            rows.append(row)
    return rows, incomplete


def _signed_pp(x: float) -> str:
    val = 0.0 if abs(x) < 1e-12 else x
    return f"{100 * val:+.1f}"


def format_leaderboard(
    rows: list[dict], tracks: dict[str, str] = TRACKS, paired: list[str] = PAIRED
) -> tuple[str, int, int]:
    """Build the markdown leaderboard table for models complete on all tracks."""
    if not tracks:
        return "", 0, 0
    active_paired = [t for t in paired if t in tracks]
    unpaired = [t for t in tracks if t not in active_paired]
    by: dict[str, dict[str, dict]] = {}
    for r in rows:
        by.setdefault(r["model"], {})[r["task"]] = r
    complete = {m: t for m, t in by.items() if all(k in t for k in tracks)}
    header_parts = ["Rank", "Model", "Size", "Bangla score"]
    for t in active_paired:
        header_parts.extend([f"{tracks[t]} en", f"{tracks[t]} bn", "gap"])
    for t in unpaired:
        header_parts.append(f"{tracks[t]} bn")
    if active_paired:
        header_parts.append("Mean gap")
    lines = [
        "| " + " | ".join(header_parts) + " |",
        "|" + "---|" * len(header_parts),
    ]
    order = sorted(
        complete,
        key=lambda m: (
            -sum(complete[m][t]["bn"] for t in tracks),
            -sum(complete[m][t]["gap"] for t in active_paired),
            m,
        ),
    )
    for rank, m in enumerate(order, 1):
        t = complete[m]
        size_label = next(iter(t.values()))["size"]
        score = sum(t[k]["bn"] for k in tracks) / len(tracks)
        row_parts = [str(rank), m, size_label, f"**{pct(score)}**"]
        for k in active_paired:
            row_parts.extend([pct(t[k]["en"]), pct(t[k]["bn"]), _signed_pp(t[k]["gap"])])
        for k in unpaired:
            row_parts.append(pct(t[k]["bn"]))
        if active_paired:
            gaps = sum(t[k]["gap"] for k in active_paired) / len(active_paired)
            row_parts.append(_signed_pp(gaps))
        lines.append("| " + " | ".join(row_parts) + " |")
    return "\n".join(lines) + "\n", len(complete), len(by) - len(complete)


def _format_cell(col: str, val) -> str:
    if val is None:
        return ""
    if col == "mcnemar_p":
        return f"{val:.6g}"
    if isinstance(val, float):
        return f"{val:.4f}"
    return str(val)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def write_outputs(rows: list[dict], root: Path = ROOT) -> tuple[str, int, int]:
    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    scores_path = results_dir / "scores.csv"
    fd, tmp_name = tempfile.mkstemp(dir=results_dir, prefix=".scores.csv.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(SCORE_COLS)
            for r in rows:
                writer.writerow([_format_cell(c, r.get(c)) for c in SCORE_COLS])
        tmp.replace(scores_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    table, n_complete, n_partial = format_leaderboard(rows)
    _write_text_atomic(results_dir / "leaderboard.md", table)
    return table, n_complete, n_partial


def format_diagnostics(root: Path = ROOT, tracks: dict[str, str] = TRACKS) -> str:
    """Compute reproducible econometric diagnostics across all complete models."""
    roster = load_roster(root)
    items_by_task = {t: items for t in tracks if (items := load_items(t, root=root))}
    active_tracks = list(items_by_task)
    ok_all: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    for m in roster:
        if not active_tracks:
            break
        per_task: dict[str, dict[str, dict[str, int]]] = {}
        complete = True
        for t, items in items_by_task.items():
            need = -(-len(items) // BATCH[t])
            if not (root / "results/raw" / t / m).exists():
                complete = False
                break
            got, _, _, _, done = load_run(t, m, root=root)
            langs = sorted(next(iter(items.values()))["langs"])
            if any(done.get(lang, 0) < need for lang in langs):
                complete = False
                break
            per_task[t] = {
                lang: {i: correct(it, got.get(lang, {}).get(i)) for i, it in items.items()}
                for lang in langs
            }
        if complete:
            ok_all[m] = per_task

    order = sorted(
        ok_all,
        key=lambda m: (
            -sum(sum(ok_all[m][t]["bn"].values()) / len(items_by_task[t]) for t in active_tracks),
            -sum(
                (sum(ok_all[m][t]["bn"].values()) - sum(ok_all[m][t]["en"].values())) / len(items_by_task[t])
                for t in PAIRED
                if t in items_by_task
            ),
            m,
        ),
    )
    paired_tracks = [t for t in PAIRED if t in items_by_task and items_by_task[t]]
    n_paired = sum(len(items_by_task[t]) for t in paired_tracks)
    lines: list[str] = [f"### Pooled {n_paired}-Item Paired Inference (Exact McNemar + Holm-Bonferroni)"]
    pooled = []
    if n_paired > 0:
        for m in order:
            n10 = n01 = 0
            for t in paired_tracks:
                _, t10, t01, _ = paired_contingency(
                    [ok_all[m][t]["en"][i] for i in items_by_task[t]],
                    [ok_all[m][t]["bn"][i] for i in items_by_task[t]],
                )
                n10 += t10
                n01 += t01
            p = mcnemar_exact_p(n10, n01)
            pooled.append((m, roster[m]["size"], (n01 - n10) / n_paired, n10, n01, p))
        p_holm = holm_bonferroni([row[5] for row in pooled])
        for (m, sz, gap, n10, n01, p), ph in zip(pooled, p_holm, strict=True):
            lines.append(
                f"  {m:20s} ({sz:8s}): gap={100 * gap:+6.2f}pp  en_only={n10:3d}  bn_only={n01:2d}  "
                f"p={p:.4g}  p_holm={ph:.4g}"
            )
    else:
        lines.append("  None (no paired tracks present).")

    n_total = sum(len(items) for items in items_by_task.values())
    lines.append(f"\n### Adjacent-Rank Pairwise Significance (All {n_total:,} Bangla Items)")
    for a, b in zip(order, order[1:], strict=False):
        active_tracks = [t for t in tracks if items_by_task.get(t)]
        if not active_tracks:
            break
        sa = sum(sum(ok_all[a][t]["bn"].values()) / len(items_by_task[t]) for t in active_tracks) / len(active_tracks)
        sb = sum(sum(ok_all[b][t]["bn"].values()) / len(items_by_task[t]) for t in active_tracks) / len(active_tracks)
        a_only = b_only = 0
        for t in active_tracks:
            items = items_by_task[t]
            for i in items:
                va, vb = ok_all[a][t]["bn"][i], ok_all[b][t]["bn"][i]
                if va == 1 and vb == 0:
                    a_only += 1
                elif va == 0 and vb == 1:
                    b_only += 1
        p = mcnemar_exact_p(a_only, b_only)
        lines.append(
            f"  {a:18s} ({100 * sa:5.1f}%) vs {b:18s} ({100 * sb:5.1f}%): "
            f"diff={100 * (sa - sb):+5.2f}pp  a_only={a_only:3d}  b_only={b_only:3d}  p={p:.4g}"
        )

    mmlu_items = items_by_task.get("mmlu", {})
    has_mmlu_domains = bool(mmlu_items) and all(
        isinstance(it.get("meta"), dict) and it["meta"].get("subject") in MMLU_DOMAINS
        for it in mmlu_items.values()
    )
    if has_mmlu_domains:
        lines.append("\n### MMLU Four-Domain Paired Accuracy by Model Tier")
        for tier in ("frontier", "mid", "small"):
            ms = [m for m in order if roster[m]["size"] == tier]
            if not ms:
                continue
            lines.append(f"  Tier {tier} (n={len(ms)} models):")
            for dom in ("STEM", "Humanities", "Social Sciences", "Other"):
                dom_ids = [i for i, it in mmlu_items.items() if MMLU_DOMAINS[it["meta"]["subject"]] == dom]
                if not dom_ids:
                    continue
                en_acc = sum(sum(ok_all[m]["mmlu"]["en"][i] for i in dom_ids) / len(dom_ids) for m in ms) / len(ms)
                bn_acc = sum(sum(ok_all[m]["mmlu"]["bn"][i] for i in dom_ids) / len(dom_ids) for m in ms) / len(ms)
                lines.append(
                    f"    {dom:16s} (n={len(dom_ids):2d}): en={100 * en_acc:5.1f}%  bn={100 * bn_acc:5.1f}%  "
                    f"gap={100 * (bn_acc - en_acc):+5.1f}pp"
                )

    lines.append("\n### Parser-Sensitivity Check (Hardened Single Extractor on Stored Unanswered Items)")
    recovered: list[str] = []
    for t, items in items_by_task.items():
        if not items:
            continue
        kind = next(iter(items.values()))["type"]
        for m in order:
            gained_correct: dict[str, int] = defaultdict(int)
            gained_parsed: dict[str, int] = defaultdict(int)
            for f in sorted((root / "results/raw" / t / m).glob("*.json")):
                rec = json.loads(f.read_text(encoding="utf-8"))
                ab = rec.get("answers_batch") or {}
                for k, entry in (rec.get("single") or {}).items():
                    if not isinstance(entry, dict) or k in ab or entry.get("answer") is not None or k not in items:
                        continue
                    reparsed = run.parse_single(entry.get("text"), kind=kind)
                    if reparsed is not None:
                        gained_parsed[rec["lang"]] += 1
                        if correct(items[k], reparsed):
                            gained_correct[rec["lang"]] += 1
            for lang in sorted(gained_parsed):
                recovered.append(
                    f"  {t:8s} {m:18s} {lang}: +{gained_parsed[lang]} parsed, "
                    f"+{gained_correct[lang]} correct (+{100 * gained_correct[lang] / len(items):.1f}pp)"
                )
    lines.extend(recovered if recovered else ["  None (0 changes)."])
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--diagnostics",
        action="store_true",
        help="also print pooled McNemar/Holm-Bonferroni, pairwise rank, MMLU domain, and parser diagnostics",
    )
    args = ap.parse_args()
    rows, incomplete = score_all()
    for msg in incomplete:
        print(msg)
    table, n_complete, n_partial = write_outputs(rows)
    print(table.rstrip("\n"))
    print(f"\n{n_complete} models complete on all tracks; {n_partial} partial")
    if args.diagnostics:
        print("\n" + format_diagnostics().rstrip("\n"))


if __name__ == "__main__":
    main()
