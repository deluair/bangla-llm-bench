"""Offline unit tests for bench.tokens."""

import csv
from pathlib import Path

import pytest

from bench import tokens


def test_text_strips_id_and_option_prefixes():
    item = {
        "id": "10",
        "langs": {
            "en": "[id 10]\nLine 1\nLine 2\nA) opt1\nB) opt2\nC) opt3\nD) opt4\n",
            "bn": "[id 10]\nপ্রশ্ন\nA) ক\nB) খ\nC) গ\nD) ঘ\n",
        },
    }
    assert tokens.text(item, "en") == "Line 1\nLine 2\nopt1\nopt2\nopt3\nopt4"
    assert tokens.text(item, "bn") == "প্রশ্ন\nক\nখ\nগ\nঘ"


def test_text_handles_multiline_options():
    item = {
        "id": "11",
        "langs": {
            "en": "[id 11]\nQuestion?\nA) first line\ncontinued A\nB) opt B\nC) opt C\nD) opt D\ncontinued D\n",
        },
    }
    assert tokens.text(item, "en") == "Question?\nfirst line\ncontinued A\nopt B\nopt C\nopt D\ncontinued D"


def test_count_tokens_rejects_empty_items():
    with pytest.raises(ValueError, match="empty"):
        tokens.count_tokens([], tokenizers=[("fake", lambda: str.split)])


def test_count_tokens_and_csv_quoting_with_commas(tmp_path: Path):
    items = [
        {
            "id": "0",
            "langs": {
                "en": "[id 0]\nHello world\nA) a\nB) b\nC) c\nD) d\n",
                "bn": "[id 0]\nহ্যালো বিশ্ব আজকে\nA) ক\nB) খ\nC) গ\nD) ঘ\n",
            },
        }
    ]

    class FakeEncoding:
        def __init__(self, ids):
            self.ids = ids

    fake_tokenizers = [
        ("OpenAI cl100k (GPT-4, GPT-3.5)", lambda: lambda s: s.split()),
        ("Fake HF", lambda: lambda s: FakeEncoding(list(s))),
    ]
    rows = tokens.count_tokens(items, tokenizers=fake_tokenizers)
    assert len(rows) == 2
    assert rows[0][0] == "OpenAI cl100k (GPT-4, GPT-3.5)"

    out_csv = tmp_path / "tokens.csv"
    tokens.write_tokens_csv(rows, path=out_csv)

    with open(out_csv, encoding="utf-8", newline="") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == 2
    assert parsed[0]["tokenizer"] == "OpenAI cl100k (GPT-4, GPT-3.5)"
    assert None not in parsed[0]
    assert int(parsed[0]["tokens_en"]) > 0
    assert int(parsed[0]["tokens_bn"]) > 0
    assert not (tmp_path / "tokens.csv.tmp").exists()


def test_text_fallback_preserves_short_and_non_mcq_lines():
    # Fewer than 4 lines and no option prefixes: must NOT slice off 3 chars or prepend a blank line.
    short_item = {"id": "99", "langs": {"en": "[id 99]\nHello\nWorld\n"}}
    assert tokens.text(short_item, "en") == "Hello\nWorld"

    # Partial option headers strip only matching prefixes and preserve plain lines intact.
    partial_item = {"id": "100", "langs": {"en": "[id 100]\nStem\nA) opt A\nB) opt B\n"}}
    assert tokens.text(partial_item, "en") == "Stem\nopt A\nopt B"

    # CRLF line endings normalize identically to LF without leaving stray '\r'.
    crlf_item = {
        "id": "101",
        "langs": {"en": "[id 101]\r\nQuestion?\r\nA) one\r\nB) two\r\nC) three\r\nD) four\r\n"},
    }
    assert tokens.text(crlf_item, "en") == "Question?\none\ntwo\nthree\nfour"
