"""Offline unit tests for bench.score."""

import csv
import json
import subprocess
import sys
from pathlib import Path

from bench import score


def test_correct_mcq_and_num():
    mcq_item = {"id": "1", "type": "mcq", "answer": "B"}
    assert score.correct(mcq_item, "B") == 1
    assert score.correct(mcq_item, "A") == 0
    assert score.correct(mcq_item, None) == 0

    num_item = {"id": "2", "type": "num", "answer": 42.0}
    assert score.correct(num_item, 42) == 1
    assert score.correct(num_item, 42.0000001) == 1
    assert score.correct(num_item, 42.1) == 0
    assert score.correct(num_item, "not-a-num") == 0
    assert score.correct(num_item, float("nan")) == 0
    assert score.correct(num_item, float("inf")) == 0


def test_finished_handles_normal_400_and_empty_error_batch():
    assert score.finished({"ids": ["1"], "single": {}, "answers_batch": {"1": "A"}}) is True
    assert score.finished({"ids": ["1"], "answers_batch": {"1": "A"}}) is False

    # Regression: errored batch with empty single dict MUST NOT be vacuously True!
    assert score.finished({"ids": ["1", "2"], "error": "TimeoutError", "single": {}, "answers_batch": {}}) is False

    # Errored batch where every item was recovered via single OR permanently rejected with HTTP 400.
    refused = {
        "ids": ["80", "87"],
        "error": "<HTTPError 400: 'Bad Request'>",
        "answers_batch": {},
        "single": {
            "80": {"answer": "B", "error": None},
            "87": {"answer": None, "error": "<HTTPError 400: 'Bad Request'>"},
        },
    }
    assert score.finished(refused) is True

    # Errored batch where a single re-ask failed transiently (HTTP 503) is NOT finished.
    transient = {
        "ids": ["80", "87"],
        "error": "<HTTPError 503>",
        "answers_batch": {},
        "single": {
            "80": {"answer": "B", "error": None},
            "87": {"answer": None, "error": "<HTTPError 503>"},
        },
    }
    assert score.finished(transient) is False


def test_bootstrap_deterministic_and_empty_guard():
    assert score.bootstrap([]) == (0.0, 0.0)
    assert score.bootstrap([1, 1, 1, 1], reps=200, seed=0) == (1.0, 1.0)
    lo1, hi1 = score.bootstrap([-1, 0, 0, 1, -1, 0], reps=500, seed=0)
    lo2, hi2 = score.bootstrap([-1, 0, 0, 1, -1, 0], reps=500, seed=0)
    assert (lo1, hi1) == (lo2, hi2)
    assert lo1 <= hi1


def test_score_all_ignores_hallucinated_keys_in_unanswered_count(tmp_path: Path):
    """Regression test: mistyped UUID keys in raw batch answers must never cause negative unanswered counts."""
    (tmp_path / "models.toml").write_text(
        '[models.demo-model]\nprovider = "openrouter"\nmodel = "org/demo"\nsize = "small"\n',
        encoding="utf-8",
    )
    items_dir = tmp_path / "data/items"
    items_dir.mkdir(parents=True)
    # Minimal 2-item bnexam and 2-item mmlu tracks
    bn_items = [
        {"id": "uuid-1", "type": "mcq", "answer": "A", "langs": {"bn": "q1"}},
        {"id": "uuid-2", "type": "mcq", "answer": "B", "langs": {"bn": "q2"}},
    ]
    (items_dir / "bnexam.jsonl").write_text(
        "\n".join(json.dumps(x) for x in bn_items) + "\n", encoding="utf-8"
    )
    mmlu_items = [
        {"id": "10", "type": "mcq", "answer": "A", "langs": {"en": "q10e", "bn": "q10b"}},
        {"id": "20", "type": "mcq", "answer": "C", "langs": {"en": "q20e", "bn": "q20b"}},
    ]
    (items_dir / "mmlu.jsonl").write_text(
        "\n".join(json.dumps(x) for x in mmlu_items) + "\n", encoding="utf-8"
    )

    # bnexam raw run: uuid-1 answered correctly, uuid-2 UNANSWERED, plus 3 hallucinated keys!
    bn_raw = tmp_path / "results/raw/bnexam/demo-model"
    bn_raw.mkdir(parents=True)
    (bn_raw / "bn_00.json").write_text(
        json.dumps(
            {
                "task": "bnexam",
                "model": "demo-model",
                "lang": "bn",
                "batch": 0,
                "ids": ["uuid-1", "uuid-2"],
                "answers_batch": {"uuid-1": "A", "typo-1": "C", "typo-2": "D", "typo-3": "A"},
                "single": {"uuid-2": {"answer": None, "error": None}},
                "answers": {"uuid-1": "A", "typo-1": "C", "typo-2": "D", "typo-3": "A"},
                "usage": {"prompt_tokens": 100, "cost": 0.01},
            }
        ),
        encoding="utf-8",
    )

    # mmlu raw run: complete on both en and bn
    mmlu_raw = tmp_path / "results/raw/mmlu/demo-model"
    mmlu_raw.mkdir(parents=True)
    (mmlu_raw / "en_00.json").write_text(
        json.dumps(
            {
                "lang": "en",
                "ids": ["10", "20"],
                "answers_batch": {"10": "A", "20": "C"},
                "single": {},
                "answers": {"10": "A", "20": "C"},
                "usage": {"prompt_tokens": 100, "cost": 0.01},
            }
        ),
        encoding="utf-8",
    )
    (mmlu_raw / "bn_00.json").write_text(
        json.dumps(
            {
                "lang": "bn",
                "ids": ["10", "20"],
                "answers_batch": {"10": "A", "20": "B"},
                "single": {},
                "answers": {"10": "A", "20": "B"},
                "usage": {"prompt_tokens": 250, "cost": 0.02},
            }
        ),
        encoding="utf-8",
    )

    rows, incomplete = score.score_all(root=tmp_path, tracks={"mmlu": "MMLU", "bnexam": "BD exams"})
    assert incomplete == []
    by_task = {r["task"]: r for r in rows}

    # Previously unanswered would have been 2 - 4 = -2; true unanswered is 1 (uuid-2).
    assert by_task["bnexam"]["unanswered"] == 1
    assert by_task["bnexam"]["bn"] == 0.5

    assert by_task["mmlu"]["en"] == 1.0
    assert by_task["mmlu"]["bn"] == 0.5
    assert by_task["mmlu"]["gap"] == -0.5
    assert by_task["mmlu"]["en_only"] == 1
    assert by_task["mmlu"]["bn_only"] == 0
    assert by_task["mmlu"]["mcnemar_p"] == 1.0
    assert by_task["mmlu"]["bn_en_prompt_tokens"] == 2.5
    assert by_task["mmlu"]["unanswered"] == 0

    score.write_outputs(rows, root=tmp_path)
    with open(tmp_path / "results/scores.csv", encoding="utf-8") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == 2
    assert all(int(r["unanswered"]) >= 0 for r in parsed)


def test_score_all_sums_single_costs_blanks_unreported_and_matches_batches(tmp_path: Path):
    (tmp_path / "models.toml").write_text(
        '[models.paid-m]\nprovider = "openrouter"\nmodel = "org/paid"\nsize = "small"\n'
        '[models.unbilled-m]\nprovider = "groq"\nmodel = "org/groq"\nsize = "mid"\n',
        encoding="utf-8",
    )
    items_dir = tmp_path / "data/items"
    items_dir.mkdir(parents=True)
    # 16 items -> 2 batches for mmlu (BATCH["mmlu"] = 15)
    mmlu_items = [
        {"id": str(i), "type": "mcq", "answer": "A", "langs": {"en": f"qe{i}", "bn": f"qb{i}"}}
        for i in range(16)
    ]
    (items_dir / "mmlu.jsonl").write_text("\n".join(json.dumps(x) for x in mmlu_items) + "\n", encoding="utf-8")

    # paid-m: batch 00 succeeds on both langs (100 en vs 300 bn tokens), batch 01 succeeds on en (200 tokens)
    # and errors with 400 on bn (0 batch tokens) + single re-ask costing $0.05!
    paid_dir = tmp_path / "results/raw/mmlu/paid-m"
    paid_dir.mkdir(parents=True)
    b0_ids = [str(i) for i in range(15)]
    b0_ans = {i: "A" for i in b0_ids}
    (paid_dir / "en_00.json").write_text(
        json.dumps(
            {
                "lang": "en", "batch": 0, "ids": b0_ids, "answers_batch": b0_ans, "single": {},
                "answers": b0_ans, "usage": {"prompt_tokens": 100, "cost": 0.01},
            }
        ),
        encoding="utf-8",
    )
    (paid_dir / "bn_00.json").write_text(
        json.dumps(
            {
                "lang": "bn", "batch": 0, "ids": b0_ids, "answers_batch": b0_ans, "single": {},
                "answers": b0_ans, "usage": {"prompt_tokens": 300, "cost": 0.02},
            }
        ),
        encoding="utf-8",
    )
    (paid_dir / "en_01.json").write_text(
        json.dumps(
            {
                "lang": "en", "batch": 1, "ids": ["15"], "answers_batch": {"15": "A"}, "single": {},
                "answers": {"15": "A"}, "usage": {"prompt_tokens": 200, "cost": 0.01},
            }
        ),
        encoding="utf-8",
    )
    (paid_dir / "bn_01.json").write_text(
        json.dumps(
            {
                "lang": "bn", "batch": 1, "ids": ["15"], "error": "<HTTPError 400>", "answers_batch": {},
                "single": {"15": {"answer": "A", "error": None, "usage": {"prompt_tokens": 50, "cost": 0.05}}},
                "answers": {"15": "A"},
            }
        ),
        encoding="utf-8",
    )

    # unbilled-m: groq returns no cost fields anywhere -> api_cost_usd must be None (blank in CSV).
    groq_dir = tmp_path / "results/raw/mmlu/unbilled-m"
    groq_dir.mkdir(parents=True)
    for lang, pt in (("en", 100), ("bn", 200)):
        (groq_dir / f"{lang}_00.json").write_text(
            json.dumps(
                {
                    "lang": lang, "batch": 0, "ids": b0_ids, "answers_batch": b0_ans, "single": {},
                    "answers": b0_ans, "usage": {"prompt_tokens": pt},
                }
            ),
            encoding="utf-8",
        )
        (groq_dir / f"{lang}_01.json").write_text(
            json.dumps(
                {
                    "lang": lang, "batch": 1, "ids": ["15"], "answers_batch": {"15": "A"}, "single": {},
                    "answers": {"15": "A"}, "usage": {"prompt_tokens": pt},
                }
            ),
            encoding="utf-8",
        )

    rows, incomplete = score.score_all(root=tmp_path, tracks={"mmlu": "MMLU"})
    assert incomplete == []
    by_m = {r["model"]: r for r in rows}

    # Total paid-m cost = 0.01 + 0.02 + 0.01 + 0.05 (single re-ask) = 0.09
    assert by_m["paid-m"]["api_cost_usd"] == 0.09
    # Matched-batch prompt token ratio uses ONLY batch 00 (300 / 100 = 3.0), not biased by unmatched en_01!
    assert by_m["paid-m"]["bn_en_prompt_tokens"] == 3.0
    # Unreported cost provider must stay None -> blank CSV cell.
    assert by_m["unbilled-m"]["api_cost_usd"] is None

    score.write_outputs(rows, root=tmp_path)
    with open(tmp_path / "results/scores.csv", encoding="utf-8") as f:
        csv_by_m = {r["model"]: r for r in csv.DictReader(f)}
    assert csv_by_m["paid-m"]["api_cost_usd"] == "0.0900"
    assert csv_by_m["unbilled-m"]["api_cost_usd"] == ""


def test_design_gap_ci_dispatches_stratified_and_clustered():
    # MMLU-shaped stratified items with homogeneous strata -> exact (0.0, 0.0) stratified CI.
    strat_items = {
        f"s1_{i}": {"id": f"s1_{i}", "meta": {"subject": "algebra"}} for i in range(5)
    } | {
        f"s2_{i}": {"id": f"s2_{i}", "meta": {"subject": "history"}} for i in range(5)
    }
    ok_en = {k: (1 if k.startswith("s1_") else 0) for k in strat_items}
    ok_bn = {k: (0 if k.startswith("s1_") else 1) for k in strat_items}
    assert score.design_gap_ci(strat_items, ok_en, ok_bn) == (0.0, 0.0)

    # Belebele-shaped clustered items sharing passages.
    cl_items = {
        str(i): {"id": str(i), "source_key": f"{i % 2}:https://example.org/p{i // 2}"}
        for i in range(20)
    }
    en_c = {str(i): 1 for i in range(20)}
    bn_c = {str(i): (1 if i < 10 else 0) for i in range(20)}
    lo, hi = score.design_gap_ci(cl_items, en_c, bn_c)
    assert lo < -0.5 < hi


def test_score_script_invocable_directly():
    proc = subprocess.run(
        [sys.executable, str(score.ROOT / "bench/score.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--diagnostics" in proc.stdout


def test_correct_cost_and_load_run_adversarial_edge_cases(tmp_path: Path):
    # Booleans must never coerce to 1.0/0.0 on numeric items; NaN ground truth never matches.
    assert score.correct({"id": "1", "type": "num", "answer": 1.0}, True) == 0
    assert score.correct({"id": "2", "type": "num", "answer": 0.0}, False) == 0
    assert score.correct({"id": "3", "type": "num", "answer": float("nan")}, 0.0) == 0

    # Non-finite or negative cost metadata must be ignored rather than polluting totals.
    assert score._record_cost({"usage": {"cost": float("nan")}, "single": {"1": None}}) is None
    assert score._record_cost({"usage": {"cost": -0.5}, "single": {"1": {"cost_usd": 0.02}}}) == 0.02

    # Mixed batch key types (int 0 vs missing "batch" -> stem "00") must still pair prompt tokens,
    # and duplicate finished batch records for the same batch index must not inflate completion counts.
    raw_dir = tmp_path / "results/raw/mmlu/m1"
    raw_dir.mkdir(parents=True)
    en_batch = {
        "lang": "en",
        "batch": 0,
        "ids": ["1"],
        "single": {},
        "answers": {"1": "A"},
        "usage": {"prompt_tokens": 100},
    }
    (raw_dir / "en_00.json").write_text(json.dumps(en_batch), encoding="utf-8")
    (raw_dir / "en_00_dup.json").write_text(json.dumps(en_batch), encoding="utf-8")
    (raw_dir / "bn_00.json").write_text(
        json.dumps(
            {"lang": "bn", "ids": ["1"], "single": {}, "answers": {"1": "A"}, "usage": {"prompt_tokens": 250}}
        ),
        encoding="utf-8",
    )
    _, ptok, cost, _, done = score.load_run("mmlu", "m1", root=tmp_path)
    assert ptok == {"en": 100, "bn": 250}
    assert cost is None
    assert done == {"en": 1, "bn": 1}


def test_format_leaderboard_and_diagnostics_on_subset_tracks(tmp_path: Path):
    # Empty tracks returns empty table without ZeroDivisionError.
    assert score.format_leaderboard([], tracks={}, paired=[]) == ("", 0, 0)

    # Subset track without mmlu/bnexam works and normalizes -0.0 gap to +0.0.
    subset_rows = [
        {"task": "mgsm", "model": "m1", "size": "small", "en": 0.5, "bn": 0.5, "gap": -0.0},
    ]
    table, n_comp, n_part = score.format_leaderboard(subset_rows, tracks={"mgsm": "MGSM"}, paired=["mgsm"])
    assert (n_comp, n_part) == (1, 0)
    assert "| 1 | m1 | small | **50.0** | 50.0 | 50.0 | +0.0 | +0.0 |" in table
    assert "-0.0" not in table

    # format_diagnostics on single-domain MMLU subset must not divide by zero on empty domains.
    (tmp_path / "models.toml").write_text(
        '[models.m1]\nprovider = "openrouter"\nmodel = "org/m1"\nsize = "small"\n',
        encoding="utf-8",
    )
    items_dir = tmp_path / "data/items"
    items_dir.mkdir(parents=True)
    mmlu_item = {
        "id": "0",
        "type": "mcq",
        "answer": "A",
        "meta": {"subject": "abstract_algebra"},
        "langs": {"en": "e", "bn": "b"},
    }
    (items_dir / "mmlu.jsonl").write_text(json.dumps(mmlu_item) + "\n", encoding="utf-8")
    raw_dir = tmp_path / "results/raw/mmlu/m1"
    raw_dir.mkdir(parents=True)
    for lang, ans in (("en", "A"), ("bn", "A")):
        (raw_dir / f"{lang}_00.json").write_text(
            json.dumps({"lang": lang, "batch": 0, "ids": ["0"], "single": {}, "answers": {"0": ans}}),
            encoding="utf-8",
        )
    diag = score.format_diagnostics(root=tmp_path, tracks={"mmlu": "MMLU"})
    assert "Pooled 1-Item Paired Inference" in diag
    assert "STEM" in diag
    assert "Humanities" not in diag


def test_format_diagnostics_empty_track_and_non_numeric_prompt_tokens(tmp_path: Path):
    # Empty track item file must not trigger StopIteration or ZeroDivisionError in format_diagnostics,
    # and malformed prompt_tokens / single entries must not crash load_run or format_diagnostics.
    (tmp_path / "models.toml").write_text(
        '[models.m1]\nprovider = "openrouter"\nmodel = "org/m1"\nsize = "small"\n',
        encoding="utf-8",
    )
    items_dir = tmp_path / "data/items"
    items_dir.mkdir(parents=True)
    (items_dir / "mmlu.jsonl").write_text("", encoding="utf-8")
    (items_dir / "mgsm.jsonl").write_text(
        json.dumps({"id": "0", "type": "num", "answer": 5.0, "langs": {"en": "e", "bn": "b"}}) + "\n",
        encoding="utf-8",
    )
    raw_dir = tmp_path / "results/raw/mgsm/m1"
    raw_dir.mkdir(parents=True)
    (raw_dir / "en_00.json").write_text(
        json.dumps(
            {
                "lang": "en",
                "batch": 0,
                "ids": ["0"],
                "single": {"0": None},
                "answers": {"0": 5.0},
                "usage": {"prompt_tokens": True},
            }
        ),
        encoding="utf-8",
    )
    (raw_dir / "bn_00.json").write_text(
        json.dumps(
            {
                "lang": "bn",
                "batch": 0,
                "ids": ["0"],
                "single": {},
                "answers": {"0": 5.0},
                "usage": {"prompt_tokens": "bad"},
            }
        ),
        encoding="utf-8",
    )
    _, ptok, _, _, done = score.load_run("mgsm", "m1", root=tmp_path)
    assert ptok == {}
    assert done == {"en": 1, "bn": 1}

    diag = score.format_diagnostics(root=tmp_path, tracks={"mmlu": "MMLU", "mgsm": "MGSM"})
    assert "Pooled 1-Item Paired Inference" in diag
    assert "m1" in diag
