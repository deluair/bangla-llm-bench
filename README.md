# bangla-llm-bench

**Same questions, two languages.** A reproducible paired benchmark measuring two concrete penalties facing Bengali (Bangla) users of large language models: **accuracy loss relative to English on identical questions** and **tokenizer inflation per unit of meaning**.

The suite evaluates 18 models across 5 frontier, 6 mid-size, and 7 laptop/small tiers on **1,135 items** across four tracks: **835 English-Bengali paired items** (MMLU, Belebele, MGSM) that identify the language penalty item by item, plus **300 native Bangla items** from Bangladeshi competitive exams (BCS, HSC, university, medical, and engineering admissions) with no English original.

### Economic & Digital-Access Context

Language-induced accuracy and tokenization gaps are directly consequential for digital access in Bangladesh. Official primary statistics (checked `2026-12-25`; verified primary atlas archived in [`deluair/bd-open-data@115a61c`](https://github.com/deluair/bd-open-data/tree/115a61c)) place Bangladesh at **139.95 million internet subscribers** (`124.24 million` mobile internet [`88.77%`], `15.71 million` ISP/PSTN; `79.09%` penetration; [BTRC, October 2026](https://btrc.gov.bd/pages/static-pages/6922e0a3933eb65569e27f59)) and **191.95 million mobile subscribers** ([BTRC, October 2026](https://btrc.gov.bd/pages/static-pages/6922dda8933eb65569e15c3d)), within a World Bank WDI 2025 population of **175.69 million** (`175,686,899`, [WB WDI SP.POP.TOTL](https://api.worldbank.org/v2/country/BGD/indicator/SP.POP.TOTL?format=json&mrv=5); UN WPP 2024 mid-2026 projection **177.82 million**, median age **26.30 years**, **65.83%** working-age 15–64, [UN WPP 2024](https://population.un.org/wpp/); **79.0%** adult 15+ literacy, [WB WDI SE.ADT.LITR.ZS](https://api.worldbank.org/v2/country/BGD/indicator/SE.ADT.LITR.ZS?format=json&mrv=5), 2022 latest UIS/WDI vintage) and provisional per-capita GDP of **USD 2,866** on BBS's `174.81 million` national-accounts base ([BBS FY2025-26 Provisional National Accounts](https://bbs.gov.bd/pages/static-pages/6922df6e933eb65569e21f3f)). Access is overwhelmingly mobile-first: **66.32%** of `180.15 million` active handsets (`119.47 million`) are smartphones ([BTRC Handset Penetration, November 2026](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-btrc/2026/11/206a915f-7c25-4862-abb4-59db7b5972e1.pdf)), and **75.1%** of households own a smartphone versus **9.1%** owning a computer (`3.6%` rural vs `21.1%` urban in 2024–25; individual internet use 5+ reached **59.2%** in Q4 FY2025-26, [BBS ICT Survey Q4 FY2025-26](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/8/6e0b2d74-d67c-4870-aa36-bfb35a24b36c.pdf) / [Annual Report 2024-25](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-bbs/2026/6/d3fd947e-bfbe-4d23-9a46-6436bc50f126.pdf)), amplifying the cost of small/on-device model degradation. Roughly **17.95 million** post-primary students (`17,952,580`; [BANBEIS *Education Statistics 2025*](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-banbeis/2026/8/3ad8a7f7-d67c-4753-b8cc-7a6f69f4e80e.pdf)) and **20.18 million** primary students (`20,183,048`; [DPE *APSS 2024*](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-dpe/2024/12/ef18eba7ff1b4cc29f48baf9135a7cc4.pdf)) sit inside the national examination pipeline reflected in `bnexam`.

Rapid global AI scaling has not eliminated this structural language surcharge. In 2025, global private AI investment reached **USD 344.66 billion** (`USD 170.87 billion` / `49.58%` in generative AI; U.S. `USD 285.88 billion` vs China `USD 12.41 billion`, `23.04x`; [Stanford AI Index 2026](https://hai.stanford.edu/assets/files/ai_index_report_2026.pdf)), frontier training compute scaled at **5.0x/year** (largest tracked run `9.40e26 FLOP`, [Epoch AI Trends, November 2026](https://epoch.ai/trends)), and **MLPerf Inference v6.1** recorded a **5.7x YoY** per-accelerator DeepSeek-R1 server throughput gain ([MLCommons, September 2026](https://mlcommons.org/2026/09/mlperf-inference-v6-1-results/)). Yet hardware throughput and unit inference-price declines (`40x/year` on PhD-level science, `9x–900x/year` across benchmarks; [Epoch AI](https://epoch.ai/data-insights/llm-inference-price-trends)) apply proportionally across languages: when Bengali still consumes **1.17x to 5.22x** as many tokens as semantically identical English (`1.62x–5.22x` outside Gemma 3), Bangladesh's computer-services export sector (**USD 684.15 million** in FY2025-26, `+8.68%` YoY; **USD 177.94 million** in Q1 FY2026-27; [EPB Services Statement](https://objectstorage.ap-dcc-gazipur-1.oraclecloud15.com/n/axvjbnqprylg/b/V2Ministry/o/office-epb/2026/8/1cd3ff65-ee03-499f-8ea0-328046d2c98f.docx)), students, and public agencies continue to pay an implicit **17%–422% language surcharge** on USD-billed APIs (`124.91 BDT/USD` interbank weighted average as of 2026-12-24, [Bangladesh Bank](https://www.bb.org.bd/econdata/exchange_rate/exchange_rate_24_12_2026.pdf)) alongside a **15%–81% reduction in effective context window**.

## Key Empirical Findings

All numbers below come directly from [results/scores.csv](results/scores.csv) (14 models complete on all four tracks as of 2026-09-28; reproducible via `uv run python bench/score.py --diagnostics`) and [results/tokens.csv](results/tokens.csv) (7 published tokenizers on the 285 MMLU items):

- **Frontier models nearly close the paired accuracy gap, while small dense models collapse.** Pooled across all 835 paired items, only `gemini-3-8-flash` (`-0.72 pp`, `14` EN-only vs `8` BN-only, exact McNemar `p = 0.286`, Holm–Bonferroni `p_holm = 0.286`) shows no statistically detectable Bengali penalty, with `claude-opus-5-5` on the margin (`-1.32 pp`, `17` vs `6`, unadjusted `p = 0.035`, `p_holm = 0.069`). All 12 remaining complete models incur statistically significant Bengali losses (`p_holm <= 0.0088`), reaching `-13.0` to `-26.8` mean track percentage points for 4B–8B dense models (`qwen3-8b`, `ministral-8b`, `gemma-3-4b`, `llama-3-1-8b`).
- **Translated academic breadth (`MMLU bn`) and native Bangladeshi exams (`bnexam`) jointly define the ceiling.** Frontier and top mid-tier models score **86.3–92.7%** on `bnexam`, matching or slightly exceeding their translated `MMLU bn` scores (`85.3–94.7%`). Across the 14 complete models, `MMLU bn` is the single lowest Bengali track for 7 models, `bnexam` for 6, and `MGSM bn` for 1 (`llama-3-1-8b`). Smaller open-weight models drop sharply on local Bangladeshi knowledge (`ministral-8b`: `54.0%` on `bnexam` vs `64.2%` on `MMLU bn`; `llama-3-1-8b`: `33.7%`).
- **Matched-pair discordance distinguishes true cross-lingual parity from symmetric noise.** Headline gaps alone obscure item-level instability: `qwen3-8-27b` and `gemini-3-8-flash` both record a `-0.4 pp` MGSM gap, yet `gemini-3-8-flash` disagrees across languages on **1 item** (`1` EN-only, `0` BN-only; 99.6% agreement), whereas `qwen3-8-27b` disagrees on **35 items** (`18` EN-only, `17` BN-only; 86.0% agreement, 95% CI `[-5.2, +4.4]`).
- **Bengali carries a 1.17x to 5.22x tokenizer tax despite being 4.6% shorter in characters—and tokenizer efficiency does not guarantee reasoning quality.** Across the 285 MMLU items, Bengali uses **96,722 characters** versus **101,342** in English, yet consumes up to **5.22x** as many tokens (`cl100k`), **5.13x** (`Llama 3.1`), and **4.49x** (`Qwen3`). Still, vocabulary efficiency and capacity are distinct: `gemma-3-4b` has the lowest empirical MMLU prompt-token ratio (`1.12x`) yet drops `-20.4 pp` across paired tracks, whereas `qwen3-8b` pays `3.79x` in tokens yet outscores `ministral-8b` (`1.69x`) on Bangla accuracy (`74.3%` vs `68.4%`).

<!-- LEADERBOARD -->
## Leaderboard

Results snapshot as of 2026-09-28 (14 models complete on all four tracks). Scores are percentages; gaps are Bengali minus English in percentage points. Design-aware paired bootstrap 95% confidence intervals, discordant pair counts (`en_only`, `bn_only`), exact two-sided McNemar `p`-values, re-ask counts, matched-batch prompt-token ratios, and recorded API costs (batch + single re-asks) are stored in [results/scores.csv](results/scores.csv) and rendered in [results/leaderboard.md](results/leaderboard.md).

**Partial runs in [results/raw/](results/raw/) (4 of 18 roster models):**
- `claude-haiku-4-5`: complete on 3/4 tracks in [results/scores.csv](results/scores.csv) (MMLU bn `84.2%`, gap `-4.9`; Belebele bn `91.0%`, gap `-7.0`; BD exams `80.7%`); MGSM `en` 25/25, `bn` 13/25 batches.
- `kimi-k2-6`: complete on MMLU in [results/scores.csv](results/scores.csv) (`bn 87.0%`, gap `-2.8`); partial on Belebele (`en` 33/38, `bn` 10/38), MGSM (`en` 25/25, `bn` 23/25), and BD exams (`bn` 14/20).
- `qwen3-5-9b`: partial across all four tracks (MMLU `en` 19/19 `bn` 17/19; Belebele `en` 34/38 `bn` 12/38; MGSM `en` 22/25 `bn` 8/25; BD exams `bn` 15/20).
- `gpt-6-astra`: hit its Codex/ChatGPT subscription usage limit mid-MMLU (`en` 10/19 completed batches, 8 quota-failed, 1 empty stdin batch; `bn` 1/19 legacy-format completed batch, 18 empty batches).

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

## Statistical Inference & Domain Breakdown

Implemented in pure Python stdlib in [bench/stats.py](bench/stats.py) and executed by [bench/score.py](bench/score.py):

- **Design-aware paired bootstrap (`gap_lo`, `gap_hi`, 5,000 resamples, `seed=0`):**
  - **MMLU** uses **within-stratum paired bootstrap** across all 57 subjects (`5` items per stratum), reducing CI widths by 5.6–21.4% relative to i.i.d. resampling due to cross-subject heterogeneity.
  - **Belebele** uses **passage-clustered paired bootstrap** across the 258 distinct FLORES passages (`216` single-question passages + `42` two-question pairs), yielding CI widths within ±0.54 pp of i.i.d. resampling (`-0.53` to `+0.54 pp`) and confirming low intra-passage error clustering.
  - **MGSM** uses **i.i.d. paired bootstrap** over the full 250-item test set.
- **Exact McNemar tests & multiplicity control:** For every paired track, [results/scores.csv](results/scores.csv) records discordant counts (`en_only` = $n_{10}$, `bn_only` = $n_{01}$) and exact two-sided McNemar binomial $p$-values (`mcnemar_p`), avoiding small-sample percentile bootstrap artifacts (e.g., on `mgsm`, `gemini-3-8-flash` has `en_only=1, bn_only=0` where bootstrap hits `0.0000` yet exact McNemar is `p = 1.0`). Pooled across all 835 paired items with Holm–Bonferroni family-wise adjustment across all 14 complete models (`uv run python bench/score.py --diagnostics`), only `gemini-3-8-flash` (`p_holm = 0.286`) and marginally `claude-opus-5-5` (`p = 0.035`, `p_holm = 0.069`) escape a significant penalty.
- **Adjacent-rank statistical ties (all 1,135 Bangla items):** `#1 gemini-3-8-flash (96.1%)` beats `#2 claude-opus-5-5 (94.4%)` significantly (`31` vs `12` discordant items, `p = 0.0054`), whereas `#2 claude-opus-5-5` vs `#3 gemini-3-1-pro (93.8%)` (`p = 0.441`), `#5 glm-5-3 (89.8%)` vs `#6 claude-sonnet-5 (89.1%)` (`p = 0.480`), `#7 qwen3-8-27b (84.7%)` vs `#8 gpt-oss-120b (83.1%)` (`p = 0.168`), and `#8` vs `#9 gemma-4-26b-a4b (82.2%)` (`p = 0.488`) are statistically tied at $\alpha = 0.05$.

### MMLU Four-Domain Heterogeneity by Model Tier

Grouping the 57 MMLU subjects into the standard Hendrycks et al. (2021) domains shows a clean reversal across capacity tiers: frontier models suffer their smallest Bengali loss on symbolic/technical STEM (`-1.1 pp`) and largest on Humanities/Other (`-3.8` to `-4.2 pp`), whereas small dense models collapse hardest on STEM (`-15.3 pp`) and Social Sciences (`-13.9 pp`):

| Domain (`n` items) | Frontier (`n=4`) EN / BN (gap) | Mid (`n=4`) EN / BN (gap) | Small (`n=6`) EN / BN (gap) |
|---|---:|---:|---:|
| **STEM** (`95`) | 93.9% / 92.9% (**-1.1 pp**) | 90.5% / 86.1% (**-4.5 pp**) | 75.4% / 60.2% (**-15.3 pp**) |
| **Humanities** (`65`) | 91.5% / 87.7% (**-3.8 pp**) | 80.4% / 77.3% (**-3.1 pp**) | 70.3% / 58.7% (**-11.5 pp**) |
| **Social Sciences** (`60`) | 97.9% / 96.2% (**-1.7 pp**) | 95.0% / 90.4% (**-4.6 pp**) | 83.6% / 69.7% (**-13.9 pp**) |
| **Other** (`65`) | 88.5% / 84.2% (**-4.2 pp**) | 83.8% / 77.7% (**-6.2 pp**) | 65.4% / 53.8% (**-11.5 pp**) |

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
    RAW --> SCORE["bench/score.py + bench/stats.py (design-aware CI & McNemar)"]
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
| **Belebele** | Passage reading comprehension | 300 of 900 (258 passages) | 8 | [Belebele](https://huggingface.co/datasets/facebook/belebele) `ben_Beng` | Joined to `eng_Latn` on `(link, question_number)`; answer keys agree on all 900 pairs |
| **MGSM** | Grade-school math word problems (numeric) | 250 (full test set) | 10 | [MGSM](https://huggingface.co/datasets/juletxara/mgsm) `bn` human translation of GSM8K | Row-aligned to `en`; numeric answers agree on all 250 rows |
| **BD exams** | Native Bangla knowledge (BCS, job exams, HSC, university/medical/engineering admission) | 300 of 14,750 | 15 | [hishab/bangla-mmlu](https://huggingface.co/datasets/hishab/bangla-mmlu) test split ([TituLLMs, arXiv:2502.11187](https://arxiv.org/abs/2502.11187)) | Native Bengali only (no English pair) |

- **Frozen sampling:** Drawn once with `SEED = 20261006` in [bench/prepare.py](bench/prepare.py); canonical IDs are locked in [data/ids/](data/ids/) so every model answers identical items.
- **Headline metrics:** **Bangla score** is the unweighted mean of Bengali accuracy across all four tracks (`1/4` each). **Mean gap** is the unweighted mean of `bn - en` across the three paired tracks in percentage points.

## Token Premium

Measured directly by [bench/tokens.py](bench/tokens.py) on question plus four options (stripping `[id N]` and `A) `..`D) ` prompt scaffolding, including multi-line options) across all 285 MMLU items. Full output is saved in [results/tokens.csv](results/tokens.csv):

| Tokenizer | English tokens | Bengali tokens | Bengali / English |
|---|---:|---:|---:|
| Gemma 3 | 23,004 | 27,012 | 1.17 |
| OpenAI o200k (GPT-4o and later) | 22,060 | 35,679 | 1.62 |
| Mistral Nemo (Tekken) | 23,080 | 42,963 | 1.86 |
| DeepSeek-V3 | 21,951 | 41,614 | 1.90 |
| Qwen3 | 22,679 | 101,727 | 4.49 |
| Llama 3.1 | 22,469 | 115,158 | 5.13 |
| OpenAI cl100k (GPT-4, GPT-3.5) | 22,199 | 115,861 | 5.22 |

Empirical API prompt-token ratios (`bn_en_prompt_tokens` in [results/scores.csv](results/scores.csv)) are computed strictly over **matched batch indices** where both `en` and `bn` recorded positive OpenAI-compatible `prompt_tokens`. They closely track these offline counts (e.g., `1.12x` for Gemma 3 4B vs `4.35x` for Llama 3.1 8B on MMLU, slightly dampened by shared English batch instructions). Agentic CLI routes (`claude`, `agy`, `codex`) are intentionally omitted from `bn_en_prompt_tokens` because their `input_tokens` include large CLI system prompts and caches rather than pure question prompts.

## Protocol & Accounting Hygiene

- **Uniform prompt format:** Questions are sent in fixed batches (`15` for MMLU/BD exams, `8` for Belebele, `10` for MGSM) with English instructions in both languages so only question content varies (matching OpenAI `simple-evals` MMMLU). Replies must end with a JSON line `{"answers": {"<id>": "<letter or number>"}}`.
- **Format-resilient scoring with single-item recovery:** `parse_answers` in [bench/run.py](bench/run.py) scans `"answers":` blocks right-to-left (ignoring trailing prose mentions) and filters strictly to valid batch IDs. Any omitted or mistyped-ID question is automatically re-asked alone (`Reply with only the letter` or `ANSWER: <number>`) and stored under `"single"` in the raw JSON. Prompt-level `HTTP 400` content-filter refusals are preserved across resumes without re-billing completed single re-asks, whereas auth/config errors (`HTTP 401/403/404` or missing API keys) fail fast without firing doomed single calls and remain retryable on resume. Bengali digits (`০-৯`), Unicode minus/en-dash (`−`, `–`), commas, negative currency prefixes (`-$`, `-৳`, `৳-`), LaTeX `\boxed{...}`, and Bengali answer markers (`উত্তরঃ`, `উত্তরটি হল`) are normalized in numeric parsing.
- **Honest cost accounting:** `api_cost_usd` in [results/scores.csv](results/scores.csv) sums **both batch calls and single re-asks** for routes that report billing metadata (`openrouter` actual spend; `claude` CLI list-price API equivalent on subscription login) and stays blank (`""`) rather than reporting `0.0000` for routes whose responses omit cost fields (`agy`, `deepseek`, `zai`, `moonshot`, `groq`).
- **Routing and full audit trail:** Defined in [models.toml](models.toml). Frontier Claude, GPT, and Gemini models execute via vendor CLIs (`claude`, `codex`, `agy`) using subscription logins (with vendor API keys stripped from the subprocess environment). Every raw completion, single re-ask, error, token count, and cost figure is preserved under [results/raw/](results/raw/).

## Repository Layout

```text
bench/
  prepare.py   # Atomically downloads upstream datasets and builds data/items/*.jsonl
  run.py       # Batch + single re-ask evaluation runner across CLI and API providers
  score.py     # Computes accuracies, design-aware CIs, McNemar tests, scores.csv, leaderboard.md
  stats.py     # Pure-stdlib exact McNemar, Holm-Bonferroni, Wilson, stratified & cluster bootstrap
  tokens.py    # Offline tokenizer premium measurement across 7 tokenizers
data/ids/      # Committed canonical item IDs (mmlu, belebele, mgsm, bnexam)
results/
  raw/         # Immutable per-batch JSON records (3,062 files)
  scores.csv   # Full per-track metrics, design-aware 95% CIs, en_only/bn_only, mcnemar_p, tokens, costs
  leaderboard.md
  tokens.csv   # RFC-4180 CSV of tokenizer counts across the 285 MMLU items
tests/         # 60 offline pytest tests (prepare, run, score, stats, tokens, artifact invariants)
scripts/
  verify.sh    # Local verification gate (bash syntax, ruff, pytest, leak scan, link check)
models.toml    # 18-model roster (routes, model IDs, effort levels, size tiers)
run_all.sh     # Portable bash driver to validate keys, run all tracks, and rescore
```

## Quickstart & Reproducibility

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
# 1. Install runtime + dev dependencies (pandas, pyarrow, tiktoken, tokenizers, pytest, ruff)
uv sync

# 2. Run the offline verification gate (bash syntax, ruff, 60 pytest tests, leak & link checks)
bash scripts/verify.sh

# 3. Download upstream datasets and rebuild gitignored data/items/*.jsonl using frozen IDs
uv run python bench/prepare.py

# 4. Recompute results/scores.csv, results/leaderboard.md, and full statistical diagnostics
uv run python bench/score.py --diagnostics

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
- **Parser sensitivity on historical raw traces:** Historical JSON records in [results/raw/](results/raw/) are immutable. During the original 2026-09-28 run, `parse_single()` matched only the English `ANSWER:` marker. Re-evaluating all 27 unanswered items across the 14 complete models (30 across all completed track runs including `kimi-k2-6` on MMLU) with the hardened extractor (`\boxed{...}` and Bengali `উত্তর` markers; verifiable via `uv run python bench/score.py --diagnostics`) recovers 4 correct Bengali MGSM solutions for `llama-3-1-8b` (`29.2% -> 30.8%`, `+1.6 pp`; MGSM gap `-28.0 -> -26.4 pp`), while leaving all 13 other complete models unchanged (`+0.0 pp`) and altering zero leaderboard ranks.
- **Content-filter refusals count as wrong:** Permanent `HTTP 400` rejections terminate retries and score `0`. Z.ai's content filter rejects Belebele item 87 (a Panama Papers passage) for `glm-5-3` in both `en` and `bn` (`HTTPError 400`), costing 1 item on each side of the pair.
- **Sampling uncertainty:** At `n = 250–300` items per track, single-track accuracy carries a standard error of roughly 2–3 percentage points. Consult both the design-aware 95% confidence intervals and exact McNemar `p`-values in [results/scores.csv](results/scores.csv) before over-interpreting close ranks.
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

```bibtex
@misc{hossen2026banglallmbench,
  author       = {Md Deluair Hossen},
  title        = {bangla-llm-bench: Paired English-Bengali Accuracy and Tokenizer Penalty Benchmark},
  year         = {2026},
  howpublished = {\url{https://github.com/deluair/bangla-llm-bench}}
}
```
