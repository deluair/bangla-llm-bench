"""Token premium: how many more tokens the same MMLU items take in Bengali than in English.

Counts question plus four options for all sampled items with each published tokenizer.
Writes results/tokens.csv.
"""

import csv
import json
import os
import re
import tempfile
from collections.abc import Callable
from pathlib import Path

import tiktoken
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
OPTION_HEADER_RE = re.compile(r"^([ABCD])\) (.*)$")


def text(it: dict, lang: str) -> str:
    """Strip the '[id N]' header and 'A) '..'D) ' prefixes so only question and option text are counted.

    Matches the four trailing option headers ('A) '..'D) ') explicitly so multi-line options
    are handled cleanly without slicing option continuation lines.
    """
    lines = it["langs"][lang].rstrip("\r\n").splitlines()[1:]
    expected = ["D", "C", "B", "A"]
    opt_indices: dict[str, int] = {}
    search_idx = len(lines) - 1
    for letter in expected:
        while search_idx >= 0:
            m = OPTION_HEADER_RE.match(lines[search_idx])
            if m and m.group(1) == letter:
                opt_indices[letter] = search_idx
                search_idx -= 1
                break
            search_idx -= 1
    if len(opt_indices) != 4:
        return "\n".join(OPTION_HEADER_RE.sub(r"\2", line) for line in lines)
    out = list(lines)
    for idx in opt_indices.values():
        out[idx] = out[idx][3:]
    return "\n".join(out)


# (label, loader). HF repos are the vendors' own where ungated, else an exact public mirror.
TOKENIZERS: list[tuple[str, Callable[[], Callable]]] = [
    ("OpenAI o200k (GPT-4o and later)", lambda: tiktoken.get_encoding("o200k_base").encode),
    ("OpenAI cl100k (GPT-4, GPT-3.5)", lambda: tiktoken.get_encoding("cl100k_base").encode),
    ("Qwen3", lambda: Tokenizer.from_pretrained("Qwen/Qwen3-8B").encode),
    ("DeepSeek-V3", lambda: Tokenizer.from_pretrained("deepseek-ai/DeepSeek-V3").encode),
    ("Gemma 3", lambda: Tokenizer.from_pretrained("unsloth/gemma-3-4b-it").encode),
    ("Llama 3.1", lambda: Tokenizer.from_pretrained("unsloth/Meta-Llama-3.1-8B-Instruct").encode),
    ("Mistral Nemo (Tekken)", lambda: Tokenizer.from_pretrained("unsloth/Mistral-Nemo-Instruct-2407").encode),
]


def load_mmlu_items(root: Path = ROOT) -> list[dict]:
    path = root / "data/items/mmlu.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"Item file not found: {path}. Run 'uv run python bench/prepare.py' first."
        )
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _token_len(encoded) -> int:
    return len(encoded.ids) if hasattr(encoded, "ids") else len(encoded)


def count_tokens(items: list[dict], tokenizers=TOKENIZERS) -> list[tuple[str, int, int, str]]:
    if not items:
        raise ValueError("Cannot compute token ratios on an empty item list.")
    rows: list[tuple[str, int, int, str]] = []
    for label, load in tokenizers:
        enc = load()
        n = {lang: sum(_token_len(enc(text(it, lang))) for it in items) for lang in ("en", "bn")}
        if n["en"] <= 0:
            raise ValueError(f"Zero English token count for tokenizer {label!r}")
        ratio = n["bn"] / n["en"]
        rows.append((label, n["en"], n["bn"], f"{ratio:.2f}"))
        print(f"{label:34s} en {n['en']:7d}  bn {n['bn']:7d}  ratio {ratio:.2f}")
    return rows


def write_tokens_csv(rows: list[tuple[str, int, int, str]], path: Path = ROOT / "results/tokens.csv") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["tokenizer", "tokens_en", "tokens_bn", "bn_over_en"])
            writer.writerows(rows)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def main() -> None:
    items = load_mmlu_items()
    rows = count_tokens(items)
    chars = {lang: sum(len(text(it, lang)) for it in items) for lang in ("en", "bn")}
    print(f"characters: en {chars['en']}, bn {chars['bn']}")
    write_tokens_csv(rows)


if __name__ == "__main__":
    main()
