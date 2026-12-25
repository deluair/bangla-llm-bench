"""Integrity tests over committed repository configuration, IDs, scores, tokens, and leaderboard."""

import csv
import json
import math
import re
import tomllib
from pathlib import Path

from bench import run, score, stats

ROOT = Path(__file__).resolve().parent.parent
EXPECTED_COUNTS = {"mmlu": 285, "belebele": 300, "mgsm": 250, "bnexam": 300}
VALID_SIZES = {"frontier", "mid", "small"}
VALID_CLIS = {"claude", "codex", "agy"}
COST_REPORTING_ROUTES = {"claude", "openrouter"}


def test_models_toml_schema():
    roster = tomllib.loads((ROOT / "models.toml").read_text(encoding="utf-8"))["models"]
    assert len(roster) == 18
    for key, cfg in roster.items():
        assert cfg["size"] in VALID_SIZES, key
        assert "model" in cfg and cfg["model"], key
        has_cli = "cli" in cfg
        has_provider = "provider" in cfg
        assert has_cli != has_provider, f"{key} must specify exactly one of cli or provider"
        if has_cli:
            assert cfg["cli"] in VALID_CLIS, key
        else:
            assert cfg["provider"] in run.API_BASES, key


def test_committed_ids_counts_and_uniqueness():
    for task, expected in EXPECTED_COUNTS.items():
        ids = json.loads((ROOT / f"data/ids/{task}.json").read_text(encoding="utf-8"))
        assert len(ids) == expected
        assert len(set(ids)) == expected
        assert all(isinstance(i, str) and i for i in ids)


def test_scores_csv_consistency():
    roster = tomllib.loads((ROOT / "models.toml").read_text(encoding="utf-8"))["models"]
    with open(ROOT / "results/scores.csv", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == score.SCORE_COLS
        rows = list(reader)
    assert rows
    for r in rows:
        assert None not in r, f"Malformed CSV row: {r}"
        assert r["task"] in EXPECTED_COUNTS
        assert r["model"] in roster
        n = int(r["n"])
        assert n == EXPECTED_COUNTS[r["task"]]
        assert int(r["unanswered"]) >= 0, f"Negative unanswered in {r['task']}/{r['model']}"
        assert int(r["re_asked"]) >= 0
        bn = float(r["bn"])
        assert 0.0 <= bn <= 1.0
        # Honest cost accounting: only billing-reporting routes carry numeric api_cost_usd.
        if r["route"] in COST_REPORTING_ROUTES:
            assert float(r["api_cost_usd"]) >= 0.0
        else:
            assert r["api_cost_usd"] == "", f"Unexpected cost on non-billing route {r['route']}"
        if r["en"]:
            en = float(r["en"])
            gap = float(r["gap"])
            lo = float(r["gap_lo"])
            hi = float(r["gap_hi"])
            n10 = int(r["en_only"])
            n01 = int(r["bn_only"])
            p_mc = float(r["mcnemar_p"])
            assert 0.0 <= en <= 1.0
            assert abs((bn - en) - gap) <= 0.0002
            assert abs(((n01 - n10) / n) - gap) <= 0.0002
            assert 0 <= n10 <= round(en * n)
            assert 0 <= n01 <= round(bn * n)
            assert n10 + n01 <= n
            assert lo - 1e-4 <= gap <= hi + 1e-4
            expected_p = stats.mcnemar_exact_p(n10, n01)
            assert math.isclose(p_mc, expected_p, rel_tol=1e-4, abs_tol=1e-12)
            # Direct API routes report matched-batch prompt token ratios > 1; CLI routes leave blank.
            if r["route"] in VALID_CLIS:
                assert r["bn_en_prompt_tokens"] == ""
            else:
                assert float(r["bn_en_prompt_tokens"]) > 1.0
        else:
            assert r["en_only"] == "" and r["bn_only"] == "" and r["mcnemar_p"] == ""


def test_tokens_csv_well_formed_and_accurate():
    with open(ROOT / "results/tokens.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 7
    for r in rows:
        assert None not in r, f"Unquoted comma or malformed row: {r}"
        assert set(r) == {"tokenizer", "tokens_en", "tokens_bn", "bn_over_en"}
        en = int(r["tokens_en"])
        bn = int(r["tokens_bn"])
        ratio = float(r["bn_over_en"])
        assert en > 0 and bn > 0
        assert abs(round(bn / en, 2) - ratio) < 1e-9


def test_leaderboard_matches_scores_and_readme():
    with open(ROOT / "results/scores.csv", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    typed = []
    for r in csv_rows:
        n = int(r["n"])
        # Recover exact k/n accuracy from 4-decimal CSV rate (1/300 >> 1e-4) to avoid double-rounding drift.
        bn = round(float(r["bn"]) * n) / n
        item = {
            "task": r["task"],
            "model": r["model"],
            "size": r["size"],
            "bn": bn,
        }
        if r["en"]:
            en = round(float(r["en"]) * n) / n
            item["en"] = en
            item["gap"] = bn - en
        typed.append(item)

    expected_table, n_complete, _ = score.format_leaderboard(typed)
    assert n_complete == 14

    leaderboard_md = (ROOT / "results/leaderboard.md").read_text(encoding="utf-8")
    assert leaderboard_md == expected_table

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r"<!-- LEADERBOARD -->(.*?)<!-- /LEADERBOARD -->", readme, re.DOTALL)
    assert match is not None, "README.md missing LEADERBOARD markers"
    readme_table = "\n".join(line for line in match.group(1).splitlines() if line.startswith("|")) + "\n"
    assert readme_table == leaderboard_md


def test_raw_traces_structural_invariants_and_readme_file_count():
    raw_files = sorted((ROOT / "results/raw").rglob("*.json"))
    assert len(raw_files) == 3062

    seen_keys: set[tuple[str, str, str, int | str]] = set()
    for p in raw_files:
        rec = json.loads(p.read_text(encoding="utf-8"))
        assert isinstance(rec, dict), p
        assert "lang" in rec and "ids" in rec, p
        task = p.parent.parent.name
        model = p.parent.name
        bid = score._batch_key(rec, p)
        key = (task, model, rec["lang"], bid)
        assert key not in seen_keys, f"Duplicate batch key {key} in {p}"
        seen_keys.add(key)

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert f"{len(raw_files):,} JSON batch files" in readme
    assert f"{len(raw_files):,} files" in readme
