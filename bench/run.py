"""Run one track through one model.

usage: uv run python bench/run.py <task> <model-key> [--lang en,bn] [--workers 4] [--limit N]

Tracks are built by bench/prepare.py; models are defined in models.toml; API keys come from the
environment only. Each batch's raw reply is saved under results/raw/<task>/<model-key>/, so runs resume.
Protocol: questions go in batches with a JSON answer line; any question the batch reply leaves
unanswered is re-asked alone (kept under "single" in the record) before it is scored as wrong.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BATCH = {"mmlu": 15, "bnexam": 15, "belebele": 8, "mgsm": 10}
SYSTEM = "You are taking a multiple-choice exam. Answer every question."
INSTRUCTION = {
    "mcq": (
        "Answer the following {n} multiple-choice questions. Each has exactly one correct option.\n"
        "You may reason briefly, but the last line of your reply must be JSON only, of the form\n"
        '{{"answers": {{"<id>": "<A|B|C|D>", ...}}}} with one entry per question id.\n\n'
    ),
    "num": (
        "Solve the following {n} math word problems. Each answer is a single number.\n"
        "You may reason briefly, but the last line of your reply must be JSON only, of the form\n"
        '{{"answers": {{"<id>": <number>, ...}}}} with one entry per problem id, digits only.\n\n'
    ),
}
SINGLE = {
    "mcq": "Answer this multiple-choice question. Reply with only the letter of the correct option.\n\n",
    "num": "Solve this math word problem. End your reply with a line of the form: ANSWER: <number>\n\n",
}
BN_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯−–", "0123456789--")
# Signed number with optional currency ($/৳) before or after sign (+, ASCII '-', Unicode minus '−', en-dash '–').
SIGNED_CURR_NUM = (
    r"(?:[-+\u2212\u2013]\s*(?:\\?\$|৳)\s*|\s*(?:\\?\$|৳)\s*[-+\u2212\u2013]?|[-+\u2212\u2013]?)"
    r"(?:[\d০-৯][\d০-৯,]*(?:\.[\d০-৯]+)?|\.[\d০-৯]+)"
)
NON_RETRYABLE_HTTP_CODES = frozenset({400, 401, 403, 404})
PERMANENT_CONTENT_HTTP_CODES = frozenset({400})
AUTH_CONFIG_HTTP_CODES = frozenset({401, 403, 404})
STRIPPED_CLI_ENV_KEYS = frozenset({"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"})

API_BASES = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "moonshot": ("https://api.moonshot.ai/v1", "MOONSHOT_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "zai": ("https://api.z.ai/api/coding/paas/v4", "ZAI_API_KEY"),
}


class PermanentError(RuntimeError):
    """Non-retryable configuration or protocol error."""


def load_items(task: str, root: Path = ROOT) -> list[dict]:
    path = root / f"data/items/{task}.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Item file not found: {path}. Run 'uv run python bench/prepare.py' first."
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_prompt(batch: list[dict], lang: str) -> str:
    if not batch:
        raise ValueError("Cannot build a prompt for an empty batch.")
    return INSTRUCTION[batch[0]["type"]].format(n=len(batch)) + "\n".join(it["langs"][lang] for it in batch)


def cli_env() -> dict[str, str]:
    """Return environment stripped of vendor API keys so CLIs use their subscription logins."""
    return {k: v for k, v in os.environ.items() if k not in STRIPPED_CLI_ENV_KEYS}


def call_api(provider: str, model: str, prompt: str, extra: dict) -> dict:
    if provider not in API_BASES:
        raise PermanentError(f"Unknown API provider: {provider}")
    base, key_env = API_BASES[provider]
    api_key = os.environ.get(key_env)
    if not api_key:
        raise PermanentError(f"Missing required environment variable: {key_env}")
    body = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "max_tokens": extra.get("max_tokens", 16000),
    }
    body.update(extra.get("body", {}))
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "bangla-llm-bench/0.1",
        },
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        d = json.load(r)
    if not isinstance(d, dict):
        raise RuntimeError(f"{provider}: unexpected JSON payload type {type(d).__name__}")
    if "error" in d and not d.get("choices"):
        raise RuntimeError(f"{provider}: {str(d['error'])[:300]}")
    choices = d.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"{provider}: empty or malformed choices in response")
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        msg = {}
    return {"text": msg.get("content") or "", "usage": d.get("usage"), "served_by": d.get("provider")}


def _parse_json_stdout(cli: str, out: subprocess.CompletedProcess) -> dict:
    try:
        parsed = json.loads(out.stdout)
    except json.JSONDecodeError as e:
        detail = (out.stderr or out.stdout or str(e))[-300:]
        raise RuntimeError(f"{cli} rc={out.returncode}: {detail}") from e
    if not isinstance(parsed, dict):
        detail = (out.stderr or out.stdout)[-300:]
        raise RuntimeError(f"{cli} rc={out.returncode}: expected JSON object, got {type(parsed).__name__}: {detail}")
    return parsed


def call_cli(cli: str, model: str, prompt: str, extra: dict) -> dict:
    env = cli_env()
    with tempfile.TemporaryDirectory() as tmp:
        if cli == "claude":
            cmd = [
                "claude", "-p", "--model", model, "--system-prompt", SYSTEM, "--tools", "",
                "--setting-sources", "", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                "--output-format", "json", prompt,
            ]
            out = subprocess.run(
                cmd, cwd=tmp, capture_output=True, text=True, timeout=1800,
                stdin=subprocess.DEVNULL, check=False, env=env,
            )
            d = _parse_json_stdout("claude", out)
            if (
                out.returncode != 0
                or d.get("is_error")
                or str(d.get("result", "")).startswith(("Failed to authenticate", "API Error"))
            ):
                detail = str(d.get("result") or out.stderr or out.stdout)[:300]
                raise RuntimeError(f"claude rc={out.returncode}: {detail}")
            return {"text": d.get("result") or "", "usage": d.get("usage"), "cost_usd": d.get("total_cost_usd")}
        if cli == "codex":
            last = Path(tmp) / "last.txt"
            cmd = [
                "codex", "exec", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
                "--ignore-rules", "-m", model, "-c", f"model_reasoning_effort={extra.get('effort', 'medium')}",
                "-s", "read-only", "-o", str(last), "--json", SYSTEM + "\n\n" + prompt,
            ]
            out = subprocess.run(
                cmd, cwd=tmp, capture_output=True, text=True, timeout=1800,
                stdin=subprocess.DEVNULL, check=False, env=env,
            )
            usage = []
            for line in out.stdout.splitlines():
                if '"usage"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and "usage" in event:
                    usage.append(event["usage"])
            text = last.read_text(encoding="utf-8") if last.exists() else ""
            if out.returncode != 0 or not text:
                errs = [line for line in out.stdout.splitlines() if '"error"' in line or "turn.failed" in line]
                raise RuntimeError(f"codex rc={out.returncode}: {(errs[-1] if errs else out.stderr)[-300:]}")
            return {"text": text, "usage": usage[-1] if usage else None}
        if cli == "agy":
            cmd = [
                "agy", "--model", model, "--effort", extra.get("effort", "medium"), "--print-timeout", "20m",
                "--output-format", "json", "-p", SYSTEM + "\n\n" + prompt,
            ]
            out = subprocess.run(
                cmd, cwd=tmp, capture_output=True, text=True, timeout=1800,
                stdin=subprocess.DEVNULL, check=False, env=env,
            )
            d = _parse_json_stdout("agy", out)
            if out.returncode != 0 or d.get("error") or not d.get("response"):
                detail = str(d.get("error") or out.stderr or out.stdout)[-300:]
                raise RuntimeError(f"agy rc={out.returncode}: {detail}")
            return {"text": d["response"], "usage": d.get("usage")}
    raise PermanentError(f"Unknown CLI route: {cli}")


def to_number(s: str | None) -> float | None:
    if s is None or isinstance(s, bool):
        return None
    cleaned = str(s).translate(BN_DIGITS).replace(",", "").strip()
    if not cleaned or "_" in cleaned:
        return None
    sign = ""
    if cleaned[0] in "-+":
        sign = cleaned[0]
        cleaned = cleaned[1:].strip()
    if cleaned.startswith("\\$"):
        cleaned = cleaned[2:].strip()
    elif cleaned and cleaned[0] in "$৳":
        cleaned = cleaned[1:].strip()
    if not sign and cleaned and cleaned[0] in "-+":
        sign = cleaned[0]
        cleaned = cleaned[1:].strip()
    if not cleaned or cleaned[0] in "-+":
        return None
    try:
        val = float(sign + cleaned)
    except ValueError:
        return None
    if not math.isfinite(val):
        return None
    return 0.0 if val == 0.0 else val


def _slice_json_object(text: str, start: int) -> str:
    """If text[start:] begins with '{' (after whitespace) and closes cleanly, return only that object."""
    pos = start
    n = len(text)
    while pos < n and text[pos].isspace():
        pos += 1
    if pos >= n or text[pos] != "{":
        return text[start:]
    depth = 0
    in_str = False
    esc = False
    for idx in range(pos, n):
        ch = text[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[pos:idx + 1]
    return text[pos:]


def parse_answers(text: str | None, kind: str = "mcq", valid_ids: set[str] | None = None) -> dict:
    """Extract id -> answer pairs after the last valid '"answers":' JSON key (tolerant of truncated JSON)."""
    if not text:
        return {}
    key = r'"(?:\[?id\s*)?([\w-]+)\]?"\s*:\s*'
    matches = list(re.finditer(r'"answers"\s*:', text))
    if not matches:
        return {}
    for m in reversed(matches):
        chunk = _slice_json_object(text, m.end())
        if kind == "mcq":
            cand = {k: v.upper() for k, v in re.findall(key + r'"\s*\(?([A-Da-d])\b', chunk)}
        else:
            pairs = re.findall(key + r'"?\s*(' + SIGNED_CURR_NUM + ")", chunk)
            cand = {k: n for k, v in pairs if (n := to_number(v)) is not None}
        if valid_ids is not None:
            cand = {k: v for k, v in cand.items() if k in valid_ids}
        if cand:
            return cand
    return {}


def parse_single(text: str | None, kind: str = "mcq"):
    if not text:
        return None
    if kind == "mcq":
        letters = re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", text)
        if letters:
            return letters[-1]
        # Accept a standalone lowercase option reply ("b", "(c)", "d.") without matching "a" in prose.
        solo = re.fullmatch(r"\s*\(?([A-Da-d])\)?\.?\s*", text)
        return solo.group(1).upper() if solo else None
    # 1. Explicit English "ANSWER:" marker (with optional markdown bold, currency, or LaTeX \boxed{...})
    m = re.findall(
        r"ANSWER\**\s*:\s*\**\s*(?:\$?\\boxed\{\s*)?(" + SIGNED_CURR_NUM + ")",
        text,
        flags=re.IGNORECASE,
    )
    if m:
        return to_number(m[-1])
    # 2. LaTeX \boxed{...} final answer fallback (common in small math-tuned models)
    m = re.findall(r"\\boxed\{\s*(" + SIGNED_CURR_NUM + r")\s*\}", text)
    if m:
        return to_number(m[-1])
    # 3. Bengali answer markers ("উত্তর:", "উত্তরঃ", "উত্তরটি হল", "চূড়ান্ত উত্তর হল")
    m = re.findall(
        r"(?:চূড়ান্ত\s+)?উত্তর(?:টি)?\s*(?:হল|হলো)?\s*[:ঃ]?\s*\**\s*(?:হল|হলো)?\s*[:ঃ]?\s*\**\s*("
        + SIGNED_CURR_NUM
        + ")",
        text,
    )
    return to_number(m[-1]) if m else None


def call(cfg: dict, prompt: str, retries: int = 3, sleep_fn=time.sleep) -> dict:
    if ("cli" in cfg) == ("provider" in cfg) or not cfg.get("model"):
        err = PermanentError("Model config must specify 'model' and exactly one of 'cli' or 'provider'")
        return {"text": "", "error": repr(err)[:500]}
    r = {}
    for attempt in range(retries):
        try:
            if "cli" in cfg:
                return call_cli(cfg["cli"], cfg["model"], prompt, cfg)
            return call_api(cfg["provider"], cfg["model"], prompt, cfg)
        except PermanentError as e:
            return {"text": "", "error": repr(e)[:500]}
        except urllib.error.HTTPError as e:
            code = e.code
            r = {"text": "", "error": repr(e)[:500]}
            try:
                e.close()
            except Exception:  # noqa: BLE001
                pass
            if code in NON_RETRYABLE_HTTP_CODES:
                return r
            if attempt + 1 < retries:
                sleep_fn(15 * (attempt + 1))
        except Exception as e:  # noqa: BLE001 -- network, rate limit, CLI hiccup: retry, then record the failure
            r = {"text": "", "error": repr(e)[:500]}
            if attempt + 1 < retries:
                sleep_fn(15 * (attempt + 1))
    return r


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1, allow_nan=False)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _is_permanent_content_error(err: str | None) -> bool:
    text = err or ""
    return any(f"HTTPError {code}" in text for code in PERMANENT_CONTENT_HTTP_CODES)


def _is_auth_or_config_error(err: str | None) -> bool:
    text = err or ""
    return "PermanentError(" in text or any(f"HTTPError {code}" in text for code in AUTH_CONFIG_HTTP_CODES)


def _all_resolved_via_single(valid_ids: set[str], existing_single: dict) -> bool:
    if not valid_ids:
        return False
    for item_id in valid_ids:
        prev = existing_single.get(item_id) or {}
        if prev.get("answer") is not None:
            continue
        if _is_permanent_content_error(prev.get("error")):
            continue
        return False
    return True


def run_batch(cfg: dict, task: str, key: str, lang: str, idx: int, batch: list[dict], root: Path = ROOT) -> dict:
    if not batch:
        raise ValueError("Cannot run an empty batch.")
    kind = batch[0]["type"]
    valid_ids = {str(it["id"]) for it in batch}
    path = root / "results/raw" / task / key / f"{lang}_{idx:02d}.json"
    rec = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    existing_single = rec.get("single", {}) if rec else {}
    # Skip re-calling (and re-billing) batches that already completed cleanly (even with empty visible text
    # after reasoning-token exhaustion), failed with a prompt-level HTTP 400 refusal, or resolved every item via single.
    already_completed_batch = rec is not None and (
        _is_permanent_content_error(rec.get("error"))
        or (not rec.get("error") and (bool(rec.get("text")) or "single" in rec))
        or _all_resolved_via_single(valid_ids, existing_single)
    )
    need_batch_call = not already_completed_batch
    if need_batch_call:
        t0 = time.time()
        r = call(cfg, build_prompt(batch, lang))
        rec = {
            "task": task, "model": key, "lang": lang, "batch": idx,
            "ids": [str(it["id"]) for it in batch],
            "seconds": round(time.time() - t0, 1),
            **r,
        }
        if existing_single:
            rec["single"] = existing_single
    rec["answers_batch"] = parse_answers(rec.get("text", ""), kind, valid_ids=valid_ids)
    single = rec.get("single", {})
    # Do not fire N doomed single re-asks when the batch failed with an auth/config error (401/403/404/PermanentError);
    # keep the batch retryable on resume once credentials or config are fixed.
    if not _is_auth_or_config_error(rec.get("error")):
        for it in batch:
            k = str(it["id"])
            prev = single.get(k) or {}
            if k in rec["answers_batch"] or prev.get("answer") is not None:
                continue
            if _is_permanent_content_error(prev.get("error")):
                continue
            r = call(cfg, SINGLE[kind] + it["langs"][lang])
            entry = {
                "text": r.get("text", "")[-2000:], "error": r.get("error"), "usage": r.get("usage"),
                "answer": parse_single(r.get("text", ""), kind),
            }
            if r.get("cost_usd") is not None:
                entry["cost_usd"] = r["cost_usd"]
            if r.get("served_by") is not None:
                entry["served_by"] = r["served_by"]
            single[k] = entry
            if _is_auth_or_config_error(r.get("error")):
                break
    rec["single"] = single
    rec["answers"] = {
        **{k: v["answer"] for k, v in single.items() if k in valid_ids and v.get("answer") is not None},
        **rec["answers_batch"],
    }
    _write_json_atomic(path, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=sorted(BATCH))
    ap.add_argument("model")
    ap.add_argument("--lang", default="")
    ap.add_argument("--workers", type=int, default=None, help="worker threads (default: model config or 4)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N batches per language (pilot)")
    a = ap.parse_args()
    if a.workers is not None and a.workers < 1:
        sys.exit(f"--workers must be >= 1, got {a.workers}")
    if a.limit < 0:
        sys.exit(f"--limit must be >= 0, got {a.limit}")
    roster = tomllib.loads((ROOT / "models.toml").read_text(encoding="utf-8"))["models"]
    if a.model not in roster:
        sys.exit(f"Unknown model {a.model!r}. Valid keys: {', '.join(roster)}")
    cfg = roster[a.model]
    effective_workers = a.workers if a.workers is not None else cfg.get("workers", 4)
    if effective_workers < 1:
        sys.exit(f"Effective workers must be >= 1, got {effective_workers}")
    try:
        items = load_items(a.task)
    except FileNotFoundError as e:
        sys.exit(str(e))
    if not items:
        sys.exit(f"No items found for task {a.task!r}.")
    available_langs = sorted(items[0]["langs"], reverse=True)
    if a.lang:
        langs = list(dict.fromkeys(x.strip() for x in a.lang.split(",") if x.strip()))
        if not langs:
            sys.exit(f"--lang contained no valid language codes; available: {available_langs}")
    else:
        langs = available_langs
    invalid_langs = [lang for lang in langs if lang not in items[0]["langs"]]
    if invalid_langs:
        sys.exit(f"Unsupported language(s) {invalid_langs} for task {a.task!r}; available: {available_langs}")
    size = BATCH[a.task]
    batches = [items[i:i + size] for i in range(0, len(items), size)]
    if a.limit:
        batches = batches[:a.limit]
    jobs = [(lang, i, b) for lang in langs for i, b in enumerate(batches)]
    with ThreadPoolExecutor(effective_workers) as ex:
        recs = list(ex.map(lambda j: run_batch(cfg, a.task, a.model, *j), jobs))
    for lang in langs:
        rs = [r for r in recs if r["lang"] == lang]
        n = sum(len(r["ids"]) for r in rs)
        n_ans = sum(len(r["answers"]) for r in rs)
        n_single = sum(len(r["single"]) for r in rs)
        n_fail = sum(1 for r in rs if r.get("error"))
        print(f"{a.task} {a.model} {lang}: {n_ans}/{n} answered, {n_single} re-asked singly, {n_fail} failed batches")


if __name__ == "__main__":
    main()
