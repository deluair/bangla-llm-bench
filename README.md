# bangla-llm-bench

**Same questions, two languages.** A reproducible paired benchmark measuring two concrete penalties facing Bengali (Bangla) users of large language models: **accuracy loss relative to English on identical questions** and **tokenizer inflation per unit of meaning**.

The suite evaluates 18 models across 5 frontier, 6 mid-size, and 7 laptop/small tiers on **1,135 items** across four tracks: **835 English-Bengali paired items** (MMLU, Belebele, MGSM) that identify the language penalty item by item, plus **300 native Bangla items** from Bangladeshi competitive exams (BCS, HSC, university, medical, and engineering admissions) with no English original.

## Key Empirical Findings

All numbers below come directly from [results/scores.csv](results/scores.csv) (14 models complete on all four tracks as of 2026-09-28) and [results/tokens.csv](results/tokens.csv) (7 published tokenizers on the 285 MMLU items):

- **Frontier models have largely closed the paired accuracy gap, while small dense models collapse.** The top three frontier models (`gemini-3-8-flash`, `claude-opus-5-5`, `gemini-3-1-pro`) score **93.8–96.1%** in Bangla with mean paired gaps of **-0.7 to -2.9 percentage points**. By contrast, 4B–8B dense models (`qwen3-8b`, `ministral-8b`, `gemma-3-4b`, `llama-3-1-8b`) drop **-13.0 to -26.8 points** on the exact same questions.
- **Native Bangladeshi exam questions remain the hardest track for every model.** Even the top-ranked frontier models (`gemini-3-8-flash` and `gemini-3-1-pro`) top out at **92.7%** on `bnexam` versus **94.7–99.6%** on translated Bengali tracks, and small models fall to **33.7–76.3%**.
- **Bengali carries a 1.17x to 5.22x tokenizer tax despite being 4.6% shorter in characters.** Across the 285 MMLU items, Bengali uses **96,722 characters** versus **101,342** in English, yet consumes up to **5.22x** as many tokens (`cl100k`), **5.13x** (`Llama 3.1`), and **4.49x** (`Qwen3`), directly inflating latency, context usage, and API spend.

<!-- LEADERBOARD -->
## Leaderboard

Results snapshot as of 2026-09-28 (14 models complete on all four tracks). Scores are percentages; gaps are Bengali minus English in percentage points. Paired bootstrap 95% confidence intervals, re-ask counts, prompt-token ratios, and API costs are recorded in [results/scores.csv](results/scores.csv) and rendered in [results/leaderboard.md](results/leaderboard.md).

**Partial runs in [results/raw/](results/raw/) (4 of 18 roster models):**
- `claude-haiku-4-5`: complete on 3/4 tracks in [results/scores.csv](results/scores.csv) (MMLU bn `84.2%`, gap `-4.9`; Belebele bn `91.0%`, gap `-7.0`; BD exams `80.7%`); MGSM `en` 25/25, `bn` 13/25 batches.
- `kimi-k2-6`: complete on MMLU in [results/scores.csv](results/scores.csv) (`bn 87.0%`, gap `-2.8`); partial on Belebele (`en` 33/38, `bn` 10/38), MGSM (`en` 25/25, `bn` 23/25), and BD exams (`bn` 14/20).
- `qwen3-5-9b`: partial across all four tracks (MMLU `en` 19/19 `bn` 17/19; Belebele `en` 34/38 `bn` 12/38; MGSM `en` 22/25 `bn` 8/25; BD exams `bn` 15/20).
- `gpt-6-astra`: hit its Codex/ChatGPT subscription usage limit mid-MMLU (`en` 10/19 completed batches, 8 quota-failed batches).

| Rank | Model | Size | Bangla score | MMLU en | MMLU bn | gap | Belebele en | Belebele bn | gap | MGSM en | MGSM bn | gap | BD exams bn | Mean gap |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | gemini-3-8-flash | frontier | **96.1** | 95.1 | 94.7 | -0.4 | 98.7 | 97.3 | -1.3 | 100.0 | 99.6 | -0.4 | 92.7 | -0.7 |
| 2 | claude-opus-5-5 | frontier | **94.4** | 91.9 | 90.5 | -1.4 | 98.0 | 96.3 | -1.7 | 99.6 | 98.8 | -0.8 | 92.0 | -1.3 |
| 3 | gemini-3-1-pro | frontier | **93.8** | 93.7 | 91.2 | -2.5 | 98.0 | 94.7 | -3.3 | 99.6 | 96.8 | -2.8 | 92.7 | -2.9 |
| 4 | deepseek-v4-1-flash | mid | **91.8** | 89.8 | 87.0 | -2.8 | 97.3 | 93.7 | -3.7 | 98.4 | 97.6 | -0.8 | 89.0 | -2.4 |
| 5 | glm-5-3 | mid | **89.8** | 89.8 | 85.6 | -4.2 | 96.7 | 92.3 | -4.3 | 99.6 | 94.8 | -4.8 | 86.3 | -4.4 |
| 6 | claude-sonnet-5 | frontier | **89.1** | 91.2 | 85.3 | -6.0 | 95.3 | 87.7 | -7.7 | 98.0 | 94.8 | -3.2 | 88.7 | -5.6 |
| 7 | qwen3-8-27b | mid | **84.7** | 84.9 | 80.4 | -4.6 | 96.3 | 90.3 | -6.0 | 92.4 | 92.0 | -0.4 | 76.0 | -3.7 |
| 8 | gpt-oss-120b | mid | **83.1** | 86.0 | 79.3 | -6.7 | 97.0 | 86.0 | -11.0 | 98.0 | 91.6 | -6.4 | 75.7 | -8.0 |
| 9 | gemma-4-26b-a4b | small | **82.2** | 85.6 | 75.4 | -10.2 | 98.0 | 87.3 | -10.7 | 97.6 | 89.6 | -8.0 | 76.3 | -9.6 |
| 10 | gpt-oss-20b | small | **79.3** | 81.4 | 73.0 | -8.4 | 95.3 | 84.3 | -11.0 | 94.8 | 91.6 | -3.2 | 68.3 | -7.5 |
| 11 | qwen3-8b | small | **74.3** | 80.4 | 66.7 | -13.7 | 95.3 | 78.3 | -17.0 | 93.6 | 85.2 | -8.4 | 67.0 | -13.0 |
| 12 | ministral-8b | small | **68.4** | 77.5 | 64.2 | -13.3 | 92.0 | 80.3 | -11.7 | 89.2 | 75.2 | -14.0 | 54.0 | -13.0 |
| 13 | gemma-3-4b | small | **51.6** | 55.8 | 43.9 | -11.9 | 81.7 | 59.3 | -22.3 | 87.6 | 60.8 | -26.8 | 42.3 | -20.4 |
| 14 | llama-3-1-8b | small | **38.2** | 61.4 | 39.3 | -22.1 | 81.0 | 50.7 | -30.3 | 57.2 | 29.2 | -28.0 | 33.7 | -26.8 |
<!-- /LEADERBOARD -->

## Architecture & Evaluation Pipeline

Every stage is file-backed, deterministic, and resumable. Source question text is fetched directly from upstream publishers into gitignored `data/raw/` and `data/items/`; only the frozen sample IDs ([data/ids/](data/ids/)) and raw model traces ([results/raw/](results/raw/), 3,062 JSON batch files) are committed.

```mermaid
flowchart LR
    SRC["Upstream Datasets (MMMLU, Belebele, MGSM, bangla-mmlu)"] --> PREP["bench/prepare.py (seed 20261006)"]
    IDS["data/ids/*.json (frozen IDs)"] --> PREP
    PREP --> ITEMS["data/items/*.jsonl (gitignored)"]
    MODELS["models.toml (18 models: CLI + API)"] --> RUN["bench/run.py (batch + single re-ask)"]
    ITEMS --> RUN
    RUN --> RAW["results/raw/task/model/*.json"]
    RAW --> SCORE["bench/score.py (paired bootstrap, 5000 resamples)"]
    ITEMS --> SCORE
    SCORE --> CSV["results/scores.csv"]
    SCORE --> LB["results/leaderboard.md"]
    ITEMS --> TOK["bench/tokens.py (7 tokenizers)"]
    TOK --> TOKCSV["results/tokens.csv"]
```

## Tracks

| Track | What it measures | Items | Batch size | Bengali source | Pairing |
|---|---|---:|---:|---|---|
| **MMLU** | Broad academic & professional knowledge (57 subjects) | 285 (5 per subject) | 15 | [OpenAI MMMLU](https://huggingface.co/datasets/openai/MMMLU) `BN_BD` human translation | Row-aligned to [English MMLU](https://openaipublic.blob.core.windows.net/simple-evals/mmlu.csv); answers and subjects agree on all 14,042 rows |
| **Belebele** | Passage reading comprehension | 300 of 900 | 8 | [Belebele](https://huggingface.co/datasets/facebook/belebele) `ben_Beng` | Joined to `eng_Latn` on `(link, question_number)`; answer keys agree on all 900 pairs |
| **MGSM** | Grade-school math word problems (numeric) | 250 (full test set) | 10 | [MGSM](https://huggingface.co/datasets/juletxara/mgsm) `bn` human translation of GSM8K | Row-aligned to `en`; numeric answers agree on all 250 rows |
| **BD exams** | Native Bangla knowledge (BCS, job exams, HSC, university/medical/engineering admission) | 300 of 14,750 | 15 | [hishab/bangla-mmlu](https://huggingface.co/datasets/hishab/bangla-mmlu) test split ([TituLLMs, arXiv:2502.11187](https://arxiv.org/abs/2502.11187)) | Native Bengali only (no English pair) |

- **Frozen sampling:** Drawn once with `SEED = 20261006` in [bench/prepare.py](bench/prepare.py); canonical IDs are locked in [data/ids/](data/ids/) so every model answers identical items.
- **Metrics:** **Bangla score** is the unweighted mean of Bengali accuracy across all four tracks. **Gap** is `bn - en` on matched items in percentage points, with 95% confidence intervals computed via paired item-level bootstrap (`5,000` resamples, `seed=0`) in [bench/score.py](bench/score.py).

## Token Premium

Measured directly by [bench/tokens.py](bench/tokens.py) on question plus four options (stripping `[id N]` and `A) `..`D) ` prompt scaffolding) across all 285 MMLU items. Full output is saved in [results/tokens.csv](results/tokens.csv):

| Tokenizer | English tokens | Bengali tokens | Bengali / English |
|---|---:|---:|---:|
| Gemma 3 | 23,004 | 27,012 | 1.17 |
| OpenAI o200k (GPT-4o and later) | 22,060 | 35,679 | 1.62 |
| Mistral Nemo (Tekken) | 23,080 | 42,963 | 1.86 |
| DeepSeek-V3 | 21,951 | 41,614 | 1.90 |
| Qwen3 | 22,679 | 101,727 | 4.49 |
| Llama 3.1 | 22,469 | 115,158 | 5.13 |
| OpenAI cl100k (GPT-4, GPT-3.5) | 22,199 | 115,861 | 5.22 |

The Bengali MMLU corpus contains **96,722 characters** versus **101,342** in English (4.6% shorter), confirming that the 1.17x–5.22x premium is purely a tokenizer vocabulary artifact rather than textual verbosity. Empirical API prompt-token ratios (`bn_en_prompt_tokens` in [results/scores.csv](results/scores.csv)) closely track these offline counts (e.g., `1.12x` for Gemma 3 4B vs `4.35x` for Llama 3.1 8B on MMLU, slightly dampened by shared English batch instructions).

## Protocol

- **Uniform prompt format:** Questions are sent in fixed batches (`15` for MMLU/BD exams, `8` for Belebele, `10` for MGSM) with English instructions in both languages so only question content varies (matching OpenAI `simple-evals` MMMLU). Replies must end with a JSON line `{"answers": {"<id>": "<letter or number>"}}`.
- **Format-resilient scoring with single-item recovery:** `parse_answers` in [bench/run.py](bench/run.py) reads pairs after the final `"answers"` block and filters strictly to valid batch IDs. Any omitted or mistyped-ID question is automatically re-asked alone (`Reply with only the letter` or `ANSWER: <number>`) and stored under `"single"` in the raw JSON. Bengali digits (`০-৯`), commas, and currency prefixes (`$`, `৳`) are normalized in numeric answers.
- **Routing and defaults:** Defined in [models.toml](models.toml). Frontier Claude, GPT, and Gemini models execute via vendor CLIs (`claude`, `codex`, `agy`) using subscription logins (with vendor API keys stripped from the subprocess environment). Open-weight and API models call OpenAI-compatible endpoints (`deepseek`, `zai`, `moonshot`, `groq`, `openrouter`), recording OpenRouter's serving provider per batch.
- **Full audit trail:** Every raw completion, single re-ask, error, token count, and cost figure is preserved under [results/raw/](results/raw/).

## Repository Layout

```text
bench/
  prepare.py   # Atomically downloads upstream datasets and builds data/items/*.jsonl
  run.py       # Batch + single re-ask evaluation runner across CLI and API providers
  score.py     # Computes accuracies, paired bootstrap 95% CIs, scores.csv, leaderboard.md
  tokens.py    # Offline tokenizer premium measurement across 7 tokenizers
data/ids/      # Committed canonical item IDs (mmlu, belebele, mgsm, bnexam)
results/
  raw/         # Immutable per-batch JSON records (3,062 files)
  scores.csv   # Full per-track metrics, 95% CIs, re-ask counts, token ratios, costs
  leaderboard.md
  tokens.csv   # RFC-4180 CSV of tokenizer counts across the 285 MMLU items
tests/         # Offline pytest suite covering prepare, run, score, tokens, and artifacts
scripts/
  verify.sh    # Local verification gate (bash syntax, ruff, pytest, leak scan, link check)
models.toml    # 18-model roster (routes, model IDs, effort levels, size tiers)
run_all.sh     # Portable bash driver to execute all tracks across models and rescore
```

## Quickstart & Reproducibility

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install runtime + dev dependencies (pandas, pyarrow, tiktoken, tokenizers, pytest, ruff)
uv sync

# 2. Run the offline verification gate (lint, unit + artifact tests, leak & link checks)
bash scripts/verify.sh

# 3. Download upstream datasets and rebuild gitignored data/items/*.jsonl using frozen IDs
uv run python bench/prepare.py

# 4. Recompute results/scores.csv and results/leaderboard.md from existing results/raw/
uv run python bench/score.py

# 5. Recompute tokenizer ratios (results/tokens.csv)
uv run python bench/tokens.py
```

To run new model evaluations (incurs provider API usage or CLI quota):

```bash
# Set only the keys required for the models you run
export OPENROUTER_API_KEY=... DEEPSEEK_API_KEY=... ZAI_API_KEY=... MOONSHOT_API_KEY=... GROQ_API_KEY=...

# Pilot a single track and model (first 2 batches per language)
uv run python bench/run.py mmlu gemma-3-4b --limit 2

# Or run all four tracks for specific model keys (or omit args for the full models.toml roster)
./run_all.sh gemma-3-4b deepseek-v4-1-flash
```

## Caveats & Limitations

- **Translation noise:** Even human-translated datasets contain artifacts. MMLU item 10 renders the group-theory coset `|Ha|` as `|হা|` in Bengali. Paired scores measure the penalty Bengali users actually experience on translated benchmarks, which includes a small share of translation noise.
- **Content-filter refusals count as wrong:** Permanent `HTTP 400` rejections terminate retries and score `0`. Z.ai's content filter rejects Belebele item 87 for `glm-5-3` in both `en` and `bn` (`HTTPError 400`), costing 1 item on each side of the pair.
- **Sampling uncertainty:** At `n = 250–300` items per track, single-track accuracy carries a standard error of roughly 2–3 percentage points. Compare the 95% confidence intervals in [results/scores.csv](results/scores.csv) before over-interpreting close ranks.
- **Asymmetric pretraining contamination:** Public English MMLU, GSM8K, and FLORES text is more likely to appear in pretraining corpora than its Bengali translations, which can widen the paired gap. The native `bnexam` track has no English original and avoids this asymmetry.
- **Scope:** Current tracks cover closed-form knowledge, reading comprehension, and math reasoning. Open-ended Bengali generation, translation quality, and safety are not yet evaluated.

## Roadmap

1. **Translation track (`en <-> bn`, chrF++)** once FLORES+ access is granted.
2. **Rubric-judged Bengali writing** evaluating spelling, grammar, and register on native-speaker samples.
3. **Primary-source Bangladesh knowledge** (constitution, economy, geography, history) with item-level citations.
4. **Bangla safety & bias** integrating [BanglaSafe](https://huggingface.co/datasets/BanglaLLM/BanglaSafe) and [BanglaSocialBias](https://huggingface.co/datasets/csebuetnlp/BanglaSocialBias).

## Licences

Code is released under the [MIT License](LICENSE). Question text is not redistributed; upstream datasets retain their original licences: OpenAI MMMLU (MIT), Belebele (CC BY-SA 4.0), and MGSM (CC BY-SA 4.0). `hishab/bangla-mmlu` lists no licence on its dataset card, which is one reason no source question text is committed to this repository.

## Citation

If you use this benchmark or its results, cite this repository alongside the upstream datasets: Hendrycks et al. 2021 (MMLU), OpenAI MMMLU, Bandarkar et al. 2024 (Belebele), Shi et al. 2023 (MGSM), and Nahin et al. 2025 (TituLLMs, [arXiv:2502.11187](https://arxiv.org/abs/2502.11187)).
