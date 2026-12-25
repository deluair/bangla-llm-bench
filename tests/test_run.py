"""Offline unit tests for bench.run."""

import io
import json
import math
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from bench import run


def test_to_number_ascii_and_bengali():
    assert run.to_number("42") == 42.0
    assert run.to_number("1,234.5") == 1234.5
    assert run.to_number("-18") == -18.0
    assert run.to_number("-$82.5") == -82.5
    assert run.to_number("৳-500") == -500.0
    assert run.to_number("-৳৫০০") == -500.0
    assert run.to_number("\\$1,250") == 1250.0
    assert run.to_number("১২,৩৪৫.৬") == 12345.6
    assert run.to_number("০") == 0.0
    assert run.to_number("--5") is None
    assert run.to_number("-$ -5") is None
    assert run.to_number("NaN") is None
    assert run.to_number("inf") is None
    assert run.to_number("not-a-number") is None
    assert run.to_number(None) is None


def test_parse_answers_mcq_and_valid_ids_filter():
    # Uses the LAST "answers" block and tolerates missing closing braces.
    text = (
        'Draft {"answers": {"10": "A"}}\n'
        'Final reasoning...\n'
        '{"answers": {"10": "b", "uuid-123": "(C)", "mistyped-uuid": "D", "[id 42]": "A"'
    )
    all_parsed = run.parse_answers(text, kind="mcq")
    assert all_parsed == {"10": "B", "uuid-123": "C", "mistyped-uuid": "D", "42": "A"}

    filtered = run.parse_answers(text, kind="mcq", valid_ids={"10", "uuid-123", "42"})
    assert filtered == {"10": "B", "uuid-123": "C", "42": "A"}
    assert "mistyped-uuid" not in filtered


def test_parse_answers_num_bengali_and_currency():
    text = '{"answers": {"0": "$1,250", "1": "৳৫০০", "2": -7.5, "3": "-$82.5", "4": "-৳১২০"}}'
    assert run.parse_answers(text, kind="num") == {
        "0": 1250.0,
        "1": 500.0,
        "2": -7.5,
        "3": -82.5,
        "4": -120.0,
    }
    assert run.parse_answers("", kind="num") == {}
    assert run.parse_answers(None, kind="mcq") == {}


def test_parse_single_mcq_and_num():
    assert run.parse_single("The correct option is C.", kind="mcq") == "C"
    assert run.parse_single("b", kind="mcq") == "B"
    assert run.parse_single("(d).", kind="mcq") == "D"
    # Must NOT match lowercase "a" inside normal English prose.
    assert run.parse_single("This is a hard question with no clear letter.", kind="mcq") is None
    assert run.parse_single(None, kind="mcq") is None

    assert run.parse_single("Step 1... ANSWER: $1,200", kind="num") == 1200.0
    assert run.parse_single("Step 1... ANSWER: -$82.50", kind="num") == -82.5
    assert run.parse_single("উত্তর... Answer: **৳৭২**", kind="num") == 72.0
    assert run.parse_single("Final **ANSWER**: 42.5", kind="num") == 42.5
    assert run.parse_single("ANSWER: $\\boxed{0}$", kind="num") == 0.0
    assert run.parse_single("Final Answer: The final answer is $\\boxed{30}$", kind="num") == 30.0
    assert run.parse_single("Final Answer: $\\boxed{\\$1,250}$", kind="num") == 1250.0
    assert run.parse_single("হিসাব শেষে উত্তরটি হল 18", kind="num") == 18.0
    assert run.parse_single("চূড়ান্ত উত্তর হল: 48", kind="num") == 48.0
    assert run.parse_single("মোট উপার্জন\nউত্তরঃ ২৭,০০০", kind="num") == 27000.0
    assert run.parse_single("No answer line here", kind="num") is None


def test_build_prompt():
    batch = [
        {"id": "1", "type": "mcq", "langs": {"en": "[id 1]\nQ1\nA) x\nB) y\nC) z\nD) w\n"}},
        {"id": "2", "type": "mcq", "langs": {"en": "[id 2]\nQ2\nA) x\nB) y\nC) z\nD) w\n"}},
    ]
    prompt = run.build_prompt(batch, "en")
    assert "Answer the following 2 multiple-choice questions." in prompt
    assert "[id 1]" in prompt and "[id 2]" in prompt


def test_cli_env_strips_vendor_keys(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-a")
    monkeypatch.setenv("OPENAI_API_KEY", "secret-o")
    monkeypatch.setenv("KEEP_THIS_VAR", "ok")
    env = run.cli_env()
    assert "ANTHROPIC_API_KEY" not in env
    assert "OPENAI_API_KEY" not in env
    assert env["KEEP_THIS_VAR"] == "ok"


def test_call_fails_fast_on_missing_api_key(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    sleeps: list[int] = []
    res = run.call({"provider": "deepseek", "model": "deepseek-flash"}, "hi", sleep_fn=sleeps.append)
    assert res["text"] == ""
    assert "DEEPSEEK_API_KEY" in res["error"]
    assert sleeps == []


def test_call_fails_fast_on_http_400(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("ZAI_API_KEY", "dummy")

    def fake_urlopen(req, timeout=900):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    sleeps: list[int] = []
    res = run.call({"provider": "zai", "model": "glm-5.3"}, "hi", sleep_fn=sleeps.append)
    assert "HTTPError 400" in res["error"]
    assert sleeps == []


def test_call_retries_transient_503_then_succeeds(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    attempts = {"n": 0}

    class DummyResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=900):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
        payload = {"choices": [{"message": {"content": "ok"}}], "usage": {"prompt_tokens": 12}, "provider": "test"}
        return DummyResp(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    sleeps: list[int] = []
    res = run.call({"provider": "openrouter", "model": "qwen/qwen3-8b"}, "hi", sleep_fn=sleeps.append)
    assert res["text"] == "ok"
    assert res["served_by"] == "test"
    assert sleeps == [15]


def test_call_api_raises_on_openrouter_200_error_body(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")

    class DummyResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=900):
        return DummyResp(json.dumps({"error": {"message": "Rate limit exceeded"}}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError, match="Rate limit exceeded"):
        run.call_api("openrouter", "qwen/qwen3-8b", "hi", {})


def test_call_cli_codex_tolerates_non_json_usage_line(monkeypatch: pytest.MonkeyPatch):
    def fake_run(cmd, **kwargs):
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_text('{"answers": {"1": "A"}}', encoding="utf-8")
        stdout = '\n'.join([
            'warning: mentions "usage" in non-json line',
            '{"type": "note", "text": "no top-level \\"usage\\" key"}',
            '{"type": "turn.completed", "usage": {"input_tokens": 100}}',
        ])
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    res = run.call_cli("codex", "gpt-6-astra", "prompt", {"effort": "medium"})
    assert res["text"] == '{"answers": {"1": "A"}}'
    assert res["usage"] == {"input_tokens": 100}


def test_call_cli_claude_surfaces_stderr_on_non_json(monkeypatch: pytest.MonkeyPatch):
    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="auth token expired")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="auth token expired"):
        run.call_cli("claude", "claude-opus-5-5", "prompt", {})


def test_run_batch_filters_hallucinated_ids_and_reasks_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    batch = [
        {"id": "uuid-1", "type": "mcq", "langs": {"bn": "[id uuid-1]\nQ1\nA) 1\nB) 2\nC) 3\nD) 4\n"}},
        {"id": "uuid-2", "type": "mcq", "langs": {"bn": "[id uuid-2]\nQ2\nA) 1\nB) 2\nC) 3\nD) 4\n"}},
    ]
    calls = []

    def fake_call(cfg, prompt):
        calls.append(prompt)
        if len(calls) == 1:
            # Batch reply mistypes uuid-2 as uuid-2-typo.
            return {"text": '{"answers": {"uuid-1": "A", "uuid-2-typo": "B"}}', "usage": {"prompt_tokens": 50}}
        return {"text": "C", "usage": {"prompt_tokens": 10}}

    monkeypatch.setattr(run, "call", fake_call)
    rec = run.run_batch({"provider": "openrouter", "model": "x"}, "bnexam", "m1", "bn", 0, batch, root=tmp_path)

    assert len(calls) == 2
    assert set(rec["answers"]) == {"uuid-1", "uuid-2"}
    assert rec["answers"] == {"uuid-1": "A", "uuid-2": "C"}
    assert "uuid-2-typo" not in rec["answers"]
    assert "uuid-2" in rec["single"]

    # Resuming the same batch makes zero new calls.
    rec2 = run.run_batch({"provider": "openrouter", "model": "x"}, "bnexam", "m1", "bn", 0, batch, root=tmp_path)
    assert len(calls) == 2
    assert rec2["answers"] == rec["answers"]


def test_run_batch_resume_preserves_permanent_400_and_single_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    batch = [
        {"id": "80", "type": "mcq", "langs": {"en": "[id 80]\nQ80\nA) 1\nB) 2\nC) 3\nD) 4\n"}},
        {"id": "87", "type": "mcq", "langs": {"en": "[id 87]\nQ87\nA) 1\nB) 2\nC) 3\nD) 4\n"}},
    ]
    calls: list[str] = []

    def fake_call(cfg, prompt):
        calls.append(prompt)
        if len(calls) == 1:
            return {"text": "", "error": "<HTTPError 400: 'Bad Request'>"}
        if "[id 80]" in prompt:
            return {"text": "B", "usage": {"prompt_tokens": 12, "cost": 0.002}, "served_by": "DeepInfra"}
        return {"text": "", "error": "<HTTPError 400: 'Bad Request'>"}

    monkeypatch.setattr(run, "call", fake_call)
    rec = run.run_batch({"provider": "openrouter", "model": "x"}, "belebele", "m1", "en", 10, batch, root=tmp_path)
    assert len(calls) == 3
    assert rec["answers"] == {"80": "B"}
    assert rec["single"]["80"]["served_by"] == "DeepInfra"
    assert rec["single"]["80"]["usage"]["cost"] == 0.002

    # Resuming after permanent 400 batch + permanent 400 single item makes ZERO additional API calls.
    rec2 = run.run_batch({"provider": "openrouter", "model": "x"}, "belebele", "m1", "en", 10, batch, root=tmp_path)
    assert len(calls) == 3
    assert rec2["answers"] == {"80": "B"}


def test_run_batch_resume_skips_completed_empty_text_and_single_recovered_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    batch = [
        {"id": "1", "type": "mcq", "langs": {"bn": "[id 1]\nQ1\nA) 1\nB) 2\nC) 3\nD) 4\n"}},
        {"id": "2", "type": "mcq", "langs": {"bn": "[id 2]\nQ2\nA) 1\nB) 2\nC) 3\nD) 4\n"}},
    ]
    calls: list[str] = []

    def fake_call(cfg, prompt):
        calls.append(prompt)
        return {"text": '{"answers": {"1": "A", "2": "B"}}', "usage": {"prompt_tokens": 20}}

    monkeypatch.setattr(run, "call", fake_call)
    raw_dir = tmp_path / "results/raw/bnexam/m1"
    raw_dir.mkdir(parents=True)

    # Case 1: reasoning-exhausted batch returned text="" with error=None and already resolved via single.
    (raw_dir / "bn_00.json").write_text(
        json.dumps(
            {
                "task": "bnexam",
                "model": "m1",
                "lang": "bn",
                "batch": 0,
                "ids": ["1", "2"],
                "text": "",
                "answers_batch": {},
                "single": {
                    "1": {"text": "A", "error": None, "answer": "A"},
                    "2": {"text": "C", "error": None, "answer": "C"},
                },
                "answers": {"1": "A", "2": "C"},
            }
        ),
        encoding="utf-8",
    )
    rec0 = run.run_batch({"provider": "moonshot", "model": "kimi"}, "bnexam", "m1", "bn", 0, batch, root=tmp_path)
    assert calls == []
    assert rec0["answers"] == {"1": "A", "2": "C"}

    # Case 2: transient batch HTTPError 429 whose items were already 100% answered via single.
    (raw_dir / "bn_01.json").write_text(
        json.dumps(
            {
                "task": "bnexam",
                "model": "m1",
                "lang": "bn",
                "batch": 1,
                "ids": ["1", "2"],
                "text": "",
                "error": "<HTTPError 429: 'Too Many Requests'>",
                "answers_batch": {},
                "single": {
                    "1": {"text": "B", "error": None, "answer": "B"},
                    "2": {"text": "D", "error": None, "answer": "D"},
                },
                "answers": {"1": "B", "2": "D"},
            }
        ),
        encoding="utf-8",
    )
    rec1 = run.run_batch({"provider": "moonshot", "model": "kimi"}, "bnexam", "m1", "bn", 1, batch, root=tmp_path)
    assert calls == []
    assert rec1["answers"] == {"1": "B", "2": "D"}

    # Case 3: legacy empty record with no "single" key MUST still be retried.
    (raw_dir / "bn_02.json").write_text(
        json.dumps({"model": "m1", "lang": "bn", "batch": 2, "ids": ["1", "2"], "text": "", "answers": {}}),
        encoding="utf-8",
    )
    rec2 = run.run_batch({"provider": "moonshot", "model": "kimi"}, "bnexam", "m1", "bn", 2, batch, root=tmp_path)
    assert len(calls) == 1
    assert rec2["answers"] == {"1": "A", "2": "B"}


def test_unicode_minus_negative_zero_and_prose_after_answers():
    # Unicode minus (U+2212) and en-dash (U+2013) normalize cleanly; -0 normalizes to +0.0; underscores/bools rejected.
    assert run.to_number("−42") == -42.0
    assert run.to_number("–18.5") == -18.5
    assert run.to_number("−$82.5") == -82.5
    assert run.to_number("৳−৫০০") == -500.0
    z = run.to_number("-0")
    assert z == 0.0 and math.copysign(1.0, z) == 1.0
    assert run.to_number("1_000") is None
    assert run.to_number(True) is None  # type: ignore[arg-type]

    assert run.parse_single("Final ANSWER: −$12.5", kind="num") == -12.5
    assert run.parse_single("উত্তরঃ −৪৫", kind="num") == -45.0

    # Trailing prose mentioning "answers" or empty "answers": must not discard the valid JSON block before it.
    mcq_reply = '{"answers": {"1": "B", "2": "D"}}\nI verified all "answers" carefully.'
    assert run.parse_answers(mcq_reply, kind="mcq", valid_ids={"1", "2"}) == {"1": "B", "2": "D"}

    num_reply = '{"answers": {"0": "−$15", "1": "৳−২০০"}}\nNote on "answers": double-checked.'
    assert run.parse_answers(num_reply, kind="num", valid_ids={"0", "1"}) == {"0": -15.0, "1": -200.0}


def test_run_batch_auth_errors_retry_on_resume_without_doomed_singles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from bench import score

    batch = [
        {"id": "1", "type": "mcq", "langs": {"en": "[id 1]\nQ1\nA) 1\nB) 2\nC) 3\nD) 4\n"}},
        {"id": "2", "type": "mcq", "langs": {"en": "[id 2]\nQ2\nA) 1\nB) 2\nC) 3\nD) 4\n"}},
    ]
    with pytest.raises(ValueError, match="empty batch"):
        run.run_batch({"provider": "openrouter", "model": "x"}, "mmlu", "m1", "en", 0, [], root=tmp_path)

    state = {"expired": True}
    calls: list[str] = []

    def fake_call(cfg, prompt):
        calls.append(prompt)
        if state["expired"]:
            return {"text": "", "error": "<HTTPError 401: 'Unauthorized'>"}
        return {"text": '{"answers": {"1": "A", "2": "C"}}', "usage": {"prompt_tokens": 30}}

    monkeypatch.setattr(run, "call", fake_call)
    rec_err = run.run_batch({"provider": "openrouter", "model": "x"}, "mmlu", "m1", "en", 0, batch, root=tmp_path)
    # Only 1 batch call fired (no N doomed single re-asks) and record is NOT treated as finished.
    assert len(calls) == 1
    assert rec_err["single"] == {}
    assert score.finished(rec_err) is False

    # After credentials are fixed, resuming MUST retry the 401 batch and succeed cleanly.
    state["expired"] = False
    rec_ok = run.run_batch({"provider": "openrouter", "model": "x"}, "mmlu", "m1", "en", 0, batch, root=tmp_path)
    assert len(calls) == 2
    assert rec_ok["answers"] == {"1": "A", "2": "C"}
    assert score.finished(rec_ok) is True


def test_cli_validation_and_protocol_guards(monkeypatch: pytest.MonkeyPatch):
    # CLI rejects invalid arguments cleanly before touching any network or provider.
    for bad_args, expected in [
        (["mmlu", "nonexistent-model"], "Unknown model"),
        (["mmlu", "gemma-3-4b", "--workers", "0"], "--workers must be >= 1"),
        (["mmlu", "gemma-3-4b", "--limit", "-1"], "--limit must be >= 0"),
    ]:
        proc = subprocess.run(
            [sys.executable, str(run.ROOT / "bench/run.py"), *bad_args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0
        assert expected in proc.stderr

    # codex CLI non-zero exit code must raise even if last.txt contains partial output.
    def fake_codex_nonzero(cmd, **kwargs):
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_text("partial", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="quota exceeded")

    monkeypatch.setattr(subprocess, "run", fake_codex_nonzero)
    with pytest.raises(RuntimeError, match="codex rc=1"):
        run.call_cli("codex", "gpt-6-astra", "prompt", {})

    # call_api rejects non-dict JSON payloads cleanly.
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")

    class ListResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=900: ListResp(b"[]"))
    with pytest.raises(RuntimeError, match="unexpected JSON payload type"):
        run.call_api("openrouter", "qwen/qwen3-8b", "hi", {})


def test_parse_answers_bounded_json_trailing_nonmatching_and_signed_decimals(monkeypatch: pytest.MonkeyPatch):
    # Trailing prose after closing '}' must not overwrite parsed answers, and a trailing
    # "answers" block with only invalid IDs must not discard an earlier valid batch block.
    mcq_reply = (
        '{"answers": {"1": "B", "2": "C"}}\n'
        'Wait: for "1": "A" was a distractor.\n'
        'Example schema: {"answers": {"example": "D"}}'
    )
    assert run.parse_answers(mcq_reply, kind="mcq", valid_ids={"1", "2"}) == {"1": "B", "2": "C"}

    # Explicit '+' signs and leading-decimal numbers normalize cleanly while double signs reject.
    assert run.to_number("+$50") == 50.0
    assert run.to_number("$+50") == 50.0
    assert run.to_number("−.5") == -0.5
    assert run.to_number(".25") == 0.25
    assert run.to_number("+-5") is None
    assert run.parse_answers('{"answers": {"0": "+$50", "1": "−.5"}}', kind="num", valid_ids={"0", "1"}) == {
        "0": 50.0,
        "1": -0.5,
    }
    assert run.parse_single("ANSWER: +$42.5", kind="num") == 42.5
    assert run.parse_single("ANSWER: -.75", kind="num") == -0.75

    # Misconfigured route fails fast with PermanentError (0 sleeps) and non-dict CLI JSON raises RuntimeError.
    sleeps: list[int] = []
    bad_cfg = run.call({"model": "orphan"}, "hi", sleep_fn=sleeps.append)
    assert "PermanentError" in bad_cfg["error"] and sleeps == []

    monkeypatch.setattr(
        subprocess, "run", lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, 0, stdout="[]", stderr="")
    )
    with pytest.raises(RuntimeError, match="expected JSON object"):
        run.call_cli("agy", "gemini-3.8-flash", "hi", {})
