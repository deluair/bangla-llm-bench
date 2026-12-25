"""Offline unit tests for bench.prepare."""

import io
import json
import random
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from bench import prepare


def test_mcq_without_and_with_passage():
    plain = prepare.mcq("10", "What is 2+2?", ["3", "4", "5", "6"])
    assert plain == "[id 10]\nWhat is 2+2?\nA) 3\nB) 4\nC) 5\nD) 6\n"

    with_passage = prepare.mcq(0, "Who won?", ["A1", "B1", "C1", "D1"], passage="A short story.")
    assert with_passage.startswith("[id 0]\nPassage: A short story.\nQuestion: Who won?\nA) A1\n")


def test_sampled_reuses_committed_ids(tmp_path: Path):
    ids_dir = tmp_path / "ids"
    ids_dir.mkdir()
    (ids_dir / "demo.json").write_text(json.dumps(["z", "a"]), encoding="utf-8")

    got = prepare.sampled("demo", ["a", "b", "c", "z"], 2, random.Random(1), ids_dir=ids_dir)
    assert got == ["z", "a"]


def test_sampled_deterministic_when_no_file(tmp_path: Path):
    ids_dir = tmp_path / "ids"
    ids_dir.mkdir()
    pop = [f"id-{i:02d}" for i in range(20)]
    first = prepare.sampled("fresh", pop, 5, random.Random(42), ids_dir=ids_dir)
    second = prepare.sampled("fresh", pop, 5, random.Random(42), ids_dir=ids_dir)
    assert first == second
    assert first == sorted(first)
    assert len(first) == 5


def test_write_preserves_explicit_ids(tmp_path: Path):
    items_dir = tmp_path / "items"
    ids_dir = tmp_path / "ids"
    items = [
        {
            "id": "0",
            "source_key": "1:https://example.org/a",
            "type": "mcq",
            "answer": "B",
            "langs": {"en": "e", "bn": "b"},
        }
    ]
    prepare.write("belebele", items, ids=["1:https://example.org/a"], items_dir=items_dir, ids_dir=ids_dir)

    saved_ids = json.loads((ids_dir / "belebele.json").read_text(encoding="utf-8"))
    assert saved_ids == ["1:https://example.org/a"]
    saved_items = [json.loads(line) for line in (items_dir / "belebele.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(saved_items) == 1
    assert saved_items[0]["id"] == "0"


def test_fetch_atomic_download_and_skip_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []

    class DummyResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=300):
        calls.append(req.full_url)
        assert req.get_header("User-agent") == prepare.USER_AGENT
        return DummyResp(b"hello-world")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    sources = {"sample.txt": "https://example.invalid/sample.txt"}
    prepare.fetch(raw_dir=tmp_path, sources=sources)
    assert (tmp_path / "sample.txt").read_bytes() == b"hello-world"
    assert not (tmp_path / "sample.txt.part").exists()
    assert len(calls) == 1

    # Second call skips existing file.
    prepare.fetch(raw_dir=tmp_path, sources=sources)
    assert len(calls) == 1

    # Zero-byte cached file is treated as broken and re-downloaded.
    (tmp_path / "sample.txt").write_bytes(b"")
    prepare.fetch(raw_dir=tmp_path, sources=sources)
    assert len(calls) == 2
    assert (tmp_path / "sample.txt").read_bytes() == b"hello-world"


def test_fetch_cleans_part_file_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    def broken_urlopen(req, timeout=300):
        raise OSError("network dropped")

    monkeypatch.setattr(urllib.request, "urlopen", broken_urlopen)
    with pytest.raises(OSError, match="network dropped"):
        prepare.fetch(raw_dir=tmp_path, sources={"bad.bin": "https://example.invalid/bad.bin"})
    assert not (tmp_path / "bad.bin").exists()
    assert not (tmp_path / "bad.bin.part").exists()


def test_builders_end_to_end_synthetic(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    items_dir = tmp_path / "items"
    ids_dir = tmp_path / "ids"
    raw_dir.mkdir()
    ids_dir.mkdir()

    # MMLU fixture (2 rows, pre-selected id "1")
    en_df = pd.DataFrame(
        {
            "Question": ["Q0", "Q1"],
            "A": ["a0", "a1"],
            "B": ["b0", "b1"],
            "C": ["c0", "c1"],
            "D": ["d0", "d1"],
            "Answer": ["A", "C"],
            "Subject": ["math", "math"],
        }
    )
    bn_df = en_df.copy()
    bn_df["Question"] = ["প্রশ্ন ০", "প্রশ্ন ১"]
    en_df.to_csv(raw_dir / "mmlu_EN.csv", index=False)
    bn_df.to_csv(raw_dir / "mmlu_BN-BD.csv", index=False)
    (ids_dir / "mmlu.json").write_text(json.dumps(["1"]), encoding="utf-8")

    prepare.build_mmlu(raw_dir=raw_dir, items_dir=items_dir, ids_dir=ids_dir)
    mmlu_items = [json.loads(line) for line in (items_dir / "mmlu.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(mmlu_items) == 1
    assert mmlu_items[0]["id"] == "1"
    assert mmlu_items[0]["answer"] == "C"
    assert "প্রশ্ন ১" in mmlu_items[0]["langs"]["bn"]

    # BNExam fixture (filters to 4-choice items)
    bnexam_df = pd.DataFrame(
        {
            "id": ["uuid-1", "uuid-2", "uuid-3choice"],
            "question": ["বাংলা ১", "বাংলা ২", "বাদ"],
            "choices": [["ক", "খ", "গ", "ঘ"], ["১", "২", "৩", "৪"], ["x", "y", "z"]],
            "answer": ["A", "D", "A"],
        }
    )
    bnexam_df.to_parquet(raw_dir / "bnmmlu_test.parquet", index=False)
    prepare.build_bnexam(raw_dir=raw_dir, items_dir=items_dir, ids_dir=ids_dir)
    bn_items = [json.loads(line) for line in (items_dir / "bnexam.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [it["id"] for it in bn_items] == ["uuid-1", "uuid-2"]

    # Belebele fixture
    en_row = {
        "link": "https://example.org/p1",
        "question_number": 1,
        "flores_passage": "Passage EN",
        "question": "Question EN?",
        "mc_answer1": "o1",
        "mc_answer2": "o2",
        "mc_answer3": "o3",
        "mc_answer4": "o4",
        "correct_answer_num": "2",
    }
    bn_row = {**en_row, "flores_passage": "অনুচ্ছেদ", "question": "প্রশ্ন?"}
    (raw_dir / "belebele_eng_Latn.jsonl").write_text(json.dumps(en_row) + "\n", encoding="utf-8")
    (raw_dir / "belebele_ben_Beng.jsonl").write_text(json.dumps(bn_row, ensure_ascii=False) + "\n", encoding="utf-8")
    prepare.build_belebele(raw_dir=raw_dir, items_dir=items_dir, ids_dir=ids_dir)
    bel_items = [json.loads(line) for line in (items_dir / "belebele.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(bel_items) == 1
    assert bel_items[0]["answer"] == "B"
    assert json.loads((ids_dir / "belebele.json").read_text(encoding="utf-8")) == ["1:https://example.org/p1"]

    # MGSM fixture (250 rows)
    mgsm_en = pd.DataFrame({"question": [f"Math {i}" for i in range(250)], "answer_number": list(range(250))})
    mgsm_bn = pd.DataFrame({"question": [f"গণিত {i}" for i in range(250)], "answer_number": list(range(250))})
    mgsm_en.to_parquet(raw_dir / "mgsm_en.parquet", index=False)
    mgsm_bn.to_parquet(raw_dir / "mgsm_bn.parquet", index=False)
    prepare.build_mgsm(raw_dir=raw_dir, items_dir=items_dir, ids_dir=ids_dir)
    mgsm_items = [json.loads(line) for line in (items_dir / "mgsm.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(mgsm_items) == 250
    assert mgsm_items[42]["answer"] == 42.0


def test_builders_raise_value_error_on_misalignment(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    items_dir = tmp_path / "items"
    ids_dir = tmp_path / "ids"
    raw_dir.mkdir()

    en_df = pd.DataFrame(
        {"Question": ["Q0"], "A": ["a"], "B": ["b"], "C": ["c"], "D": ["d"], "Answer": ["A"], "Subject": ["math"]}
    )
    bn_df = en_df.copy()
    bn_df["Answer"] = ["B"]
    en_df.to_csv(raw_dir / "mmlu_EN.csv", index=False)
    bn_df.to_csv(raw_dir / "mmlu_BN-BD.csv", index=False)
    with pytest.raises(ValueError, match="misaligned"):
        prepare.build_mmlu(raw_dir=raw_dir, items_dir=items_dir, ids_dir=ids_dir)

    mgsm_en = pd.DataFrame({"question": ["q0"], "answer_number": [1]})
    mgsm_bn = pd.DataFrame({"question": ["প্রশ্ন"], "answer_number": [2]})
    mgsm_en.to_parquet(raw_dir / "mgsm_en.parquet", index=False)
    mgsm_bn.to_parquet(raw_dir / "mgsm_bn.parquet", index=False)
    with pytest.raises(ValueError, match="250 aligned rows"):
        prepare.build_mgsm(raw_dir=raw_dir, items_dir=items_dir, ids_dir=ids_dir)


def test_fetch_rejects_empty_body_and_belebele_validates_answer_num(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    class EmptyResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=300: EmptyResp(b""))
    with pytest.raises(ValueError, match="Empty download"):
        prepare.fetch(raw_dir=tmp_path, sources={"empty.csv": "https://example.invalid/empty.csv"})
    assert not (tmp_path / "empty.csv").exists()
    assert not (tmp_path / "empty.csv.part").exists()

    # correct_answer_num = "0" must raise ValueError rather than indexing "ABCD"[-1] == "D".
    raw_dir = tmp_path / "raw"
    items_dir = tmp_path / "items"
    ids_dir = tmp_path / "ids"
    raw_dir.mkdir()
    bad_row = {
        "link": "https://example.org/p0",
        "question_number": 1,
        "flores_passage": "Passage",
        "question": "Q?",
        "mc_answer1": "a",
        "mc_answer2": "b",
        "mc_answer3": "c",
        "mc_answer4": "d",
        "correct_answer_num": "0",
    }
    (raw_dir / "belebele_eng_Latn.jsonl").write_text(json.dumps(bad_row) + "\n\n", encoding="utf-8")
    (raw_dir / "belebele_ben_Beng.jsonl").write_text(json.dumps(bad_row) + "\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid Belebele correct_answer_num"):
        prepare.build_belebele(raw_dir=raw_dir, items_dir=items_dir, ids_dir=ids_dir)

    with pytest.raises(ValueError, match="non-negative"):
        prepare.sampled("bad", ["a"], -1, random.Random(0), ids_dir=ids_dir)


def test_fetch_rejects_non_http_scheme_and_bnexam_guards_null_choices(tmp_path: Path):
    with pytest.raises(ValueError, match="Unsupported URL scheme"):
        prepare.fetch(raw_dir=tmp_path, sources={"secret.txt": "file:///etc/passwd"})

    with pytest.raises(ValueError, match="non-negative integer"):
        prepare.sampled("bad", ["a"], True, random.Random(0), ids_dir=tmp_path)  # type: ignore[arg-type]

    raw_dir = tmp_path / "raw"
    items_dir = tmp_path / "items"
    ids_dir = tmp_path / "ids"
    raw_dir.mkdir()
    ids_dir.mkdir()

    # Null/None choices row must be filtered cleanly rather than raising TypeError on len(None).
    df = pd.DataFrame(
        {
            "id": ["ok-1", "bad-null"],
            "question": ["বাংলা প্রশ্ন", "অসম্পূর্ণ"],
            "choices": [["ক", "খ", "গ", "ঘ"], None],
            "answer": ["A", "B"],
        }
    )
    df.to_parquet(raw_dir / "bnmmlu_test.parquet", index=False)
    prepare.build_bnexam(raw_dir=raw_dir, items_dir=items_dir, ids_dir=ids_dir)
    out = [json.loads(line) for line in (items_dir / "bnexam.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [it["id"] for it in out] == ["ok-1"]

    # Missing committed id must raise a descriptive ValueError.
    (ids_dir / "bnexam.json").write_text(json.dumps(["missing-id"]), encoding="utf-8")
    with pytest.raises(ValueError, match="not found in source data"):
        prepare.build_bnexam(raw_dir=raw_dir, items_dir=items_dir, ids_dir=ids_dir)
