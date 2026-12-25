"""Download the source datasets and build the item files for every track.

Question text is never committed: data/raw/ and data/items/ are gitignored, and this script
rebuilds them from the original publishers. Only the sampled ids (data/ids/) are tracked.

Tracks
  mmlu      OpenAI MMMLU Bengali (human translation of the MMLU test set) paired with English MMLU
  bnexam    hishab/bangla-mmlu: native Bangla questions from Bangladeshi exams (BCS, job, HSC, admission)
  belebele  Belebele reading comprehension, ben_Beng paired with eng_Latn on (link, question_number)
  mgsm      MGSM grade-school maths, Bengali paired with English by row
"""

import json
import random
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW, ITEMS, IDS = ROOT / "data/raw", ROOT / "data/items", ROOT / "data/ids"
SEED = 20261006
USER_AGENT = "bangla-llm-bench/0.1"
SOURCES = {
    "mmlu_EN.csv": "https://openaipublic.blob.core.windows.net/simple-evals/mmlu.csv",
    "mmlu_BN-BD.csv": "https://huggingface.co/datasets/openai/MMMLU/resolve/main/test/mmlu_BN-BD.csv",
    "bnmmlu_test.parquet": "https://huggingface.co/datasets/hishab/bangla-mmlu/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
    "belebele_ben_Beng.jsonl": "https://huggingface.co/datasets/facebook/belebele/resolve/main/data/ben_Beng.jsonl",
    "belebele_eng_Latn.jsonl": "https://huggingface.co/datasets/facebook/belebele/resolve/main/data/eng_Latn.jsonl",
    "mgsm_bn.parquet": "https://huggingface.co/datasets/juletxara/mgsm/resolve/main/bn/test-00000-of-00001.parquet",
    "mgsm_en.parquet": "https://huggingface.co/datasets/juletxara/mgsm/resolve/main/en/test-00000-of-00001.parquet",
}


def fetch(raw_dir: Path = RAW, sources: dict[str, str] = SOURCES) -> None:
    """Download any missing (or empty) source dataset files atomically."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in sources.items():
        dest = raw_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        print("download", name)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        part = raw_dir / f"{name}.part"
        try:
            with urllib.request.urlopen(req, timeout=300) as resp, open(part, "wb") as out:
                while chunk := resp.read(65536):
                    out.write(chunk)
            if part.stat().st_size == 0:
                raise ValueError(f"Empty download from {url}")
            part.replace(dest)
        except Exception:
            part.unlink(missing_ok=True)
            raise


def mcq(qid, question, options, passage=None) -> str:
    head = f"[id {qid}]\n" + (f"Passage: {passage}\nQuestion: {question}\n" if passage else f"{question}\n")
    return head + "".join(f"{k}) {v}\n" for k, v in zip("ABCD", options, strict=True))


def write(
    task: str,
    items: list[dict],
    ids: list[str] | None = None,
    items_dir: Path = ITEMS,
    ids_dir: Path = IDS,
) -> None:
    items_dir.mkdir(parents=True, exist_ok=True)
    ids_dir.mkdir(parents=True, exist_ok=True)
    items_path = items_dir / f"{task}.jsonl"
    items_tmp = items_path.with_suffix(".jsonl.tmp")
    with open(items_tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    items_tmp.replace(items_path)
    tracked_ids = ids if ids is not None else [it["id"] for it in items]
    ids_path = ids_dir / f"{task}.json"
    ids_tmp = ids_path.with_suffix(".json.tmp")
    ids_tmp.write_text(json.dumps(tracked_ids, ensure_ascii=False), encoding="utf-8")
    ids_tmp.replace(ids_path)
    langs = sorted(items[0]["langs"]) if items else []
    print(f"{task}: {len(items)} items, langs {langs}")


def sampled(task: str, population: list[str], k: int, rng: random.Random, ids_dir: Path = IDS) -> list[str]:
    """Reuse the committed id list if present, so every run scores the same items."""
    if k < 0:
        raise ValueError(f"Sample size k must be non-negative, got {k}")
    path = ids_dir / f"{task}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return sorted(rng.sample(population, k)) if k < len(population) else list(population)


def build_mmlu(raw_dir: Path = RAW, items_dir: Path = ITEMS, ids_dir: Path = IDS) -> None:
    en = pd.read_csv(raw_dir / "mmlu_EN.csv")
    bn = pd.read_csv(raw_dir / "mmlu_BN-BD.csv")
    if len(en) != len(bn) or not (en.Answer == bn.Answer).all() or not (en.Subject == bn.Subject).all():
        raise ValueError("MMLU English and Bengali datasets are misaligned in row count, answers, or subjects.")
    path = ids_dir / "mmlu.json"
    if path.exists():
        ids = json.loads(path.read_text(encoding="utf-8"))
    else:  # 5 per subject, 57 subjects
        rng = random.Random(SEED)
        ids = []
        for subject in sorted(en.Subject.unique()):
            ids += sorted(rng.sample(en.index[en.Subject == subject].tolist(), 5))
    items = [
        {
            "id": str(i),
            "type": "mcq",
            "answer": en.loc[i, "Answer"],
            "meta": {"subject": en.loc[i, "Subject"]},
            "langs": {
                lang: mcq(i, df.loc[i, "Question"], [df.loc[i, c] for c in "ABCD"])
                for lang, df in (("en", en), ("bn", bn))
            },
        }
        for i in map(int, ids)
    ]
    write("mmlu", items, items_dir=items_dir, ids_dir=ids_dir)


def build_bnexam(raw_dir: Path = RAW, items_dir: Path = ITEMS, ids_dir: Path = IDS) -> None:
    df = pd.read_parquet(raw_dir / "bnmmlu_test.parquet")
    df = df[df.choices.map(len) == 4].reset_index(drop=True)
    by_id = {r.id: r for r in df.itertuples()}
    ids = sampled("bnexam", sorted(by_id), 300, random.Random(SEED), ids_dir=ids_dir)
    items = [
        {
            "id": i,
            "type": "mcq",
            "answer": by_id[i].answer,
            "langs": {"bn": mcq(i, by_id[i].question, list(by_id[i].choices))},
        }
        for i in ids
    ]
    write("bnexam", items, items_dir=items_dir, ids_dir=ids_dir)


def build_belebele(raw_dir: Path = RAW, items_dir: Path = ITEMS, ids_dir: Path = IDS) -> None:
    rows: dict[tuple[str, int], dict[str, dict]] = {}
    for lang, code in (("bn", "ben_Beng"), ("en", "eng_Latn")):
        with open(raw_dir / f"belebele_{code}.jsonl", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                rows.setdefault((r["link"], r["question_number"]), {})[lang] = r
    paired = {f"{n}:{link}": v for (link, n), v in rows.items() if len(v) == 2}
    if not all(v["bn"]["correct_answer_num"] == v["en"]["correct_answer_num"] for v in paired.values()):
        raise ValueError("Belebele Bengali and English answer keys disagree on one or more paired items.")
    ids = sampled("belebele", sorted(paired), 300, random.Random(SEED), ids_dir=ids_dir)
    items = []
    for n, i in enumerate(ids):
        if i not in paired:
            raise ValueError(f"Committed Belebele id {i!r} not found in paired source data.")
        v = paired[i]
        ans_num = int(v["en"]["correct_answer_num"])
        if ans_num not in (1, 2, 3, 4):
            raise ValueError(f"Invalid Belebele correct_answer_num {ans_num!r} for {i!r}; expected 1..4.")
        items.append(
            {
                "id": str(n),
                "source_key": i,
                "type": "mcq",
                "answer": "ABCD"[ans_num - 1],
                "langs": {
                    lang: mcq(n, r["question"], [r[f"mc_answer{k}"] for k in range(1, 5)], r["flores_passage"])
                    for lang, r in v.items()
                },
            }
        )
    write("belebele", items, ids=ids, items_dir=items_dir, ids_dir=ids_dir)


def build_mgsm(raw_dir: Path = RAW, items_dir: Path = ITEMS, ids_dir: Path = IDS) -> None:
    en = pd.read_parquet(raw_dir / "mgsm_en.parquet")
    bn = pd.read_parquet(raw_dir / "mgsm_bn.parquet")
    if len(en) != len(bn) or len(en) != 250 or not (en.answer_number == bn.answer_number).all():
        raise ValueError("MGSM English and Bengali test sets must have 250 aligned rows with matching numeric answers.")
    ids = sampled("mgsm", [str(i) for i in range(len(en))], len(en), random.Random(SEED), ids_dir=ids_dir)
    items = [
        {
            "id": str(i),
            "type": "num",
            "answer": float(en.loc[i, "answer_number"]),
            "langs": {"en": f"[id {i}]\n{en.loc[i, 'question']}\n", "bn": f"[id {i}]\n{bn.loc[i, 'question']}\n"},
        }
        for i in map(int, ids)
    ]
    write("mgsm", items, items_dir=items_dir, ids_dir=ids_dir)


def main() -> None:
    fetch()
    build_mmlu()
    build_bnexam()
    build_belebele()
    build_mgsm()


if __name__ == "__main__":
    main()
