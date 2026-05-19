# SmartTest

**Hybrid Test Case Prioritization with Adaptive Feedback Loop**

SmartTest is a 4-stream ensemble approach that combines the best ideas from
four reproduced state-of-the-art TCP papers (AGA, RETECS, RT-CI, DeepOrder)
and adds three contributions on top: **semantic similarity analysis**,
**concept-drift-aware adaptive weighting**, and **Reciprocal-Rank-Fusion**
of heterogeneously-scaled rankers.

## TL;DR — just run this

```bash
./setup.sh      # one-time: venv + deps + datasets
./run.sh        # runs everything, generates HTML report, opens in browser
```

For a quick smoke test (80 cycles per dataset, ~1 min):
```bash
./run.sh --quick
```

For a paper-quality 10-seed evaluation with statistical significance:
```bash
./run.sh --seeds 10
```

## Architecture

```
                    CI cycle input (tests + features)
                                  │
        ┌──────────┬──────────────┼──────────────┬──────────┐
        ▼          ▼              ▼              ▼          ▼
   Stream 1   Stream 2     Stream 3        Stream 4
   ML         Semantic     Greedy          RL
   (LightGBM  (Sentence-   (AGA-style      (RETECS-style
    lambda-    transformer  failure-        contextual
    rank +     embeddings,  signature       bandit, online
    RF)        cached)      greedy)         SGD updates)
        │          │              │              │
        └──────────┴── Adaptive RRF Ensemble ────┘
                                  │
                       Priority-ordered test list
                                  │
                         (tests execute)
                                  │
                         Observed verdicts
                                  │
                  ┌──────────────┴──────────────┐
                  ▼                              ▼
          Update streams                Page-Hinkley drift
          + feature histories           detector → retrain
          (incl. RL online SGD)         + reset weights
```

## What's new in v2.0

| Upgrade                             | Why it matters |
|-------------------------------------|----------------|
| **LightGBM lambdarank** in Stream 1 | Directly optimises the ranking objective (NDCG) instead of treating TCP as classification — typically +3–5 APFD points. |
| **Reciprocal Rank Fusion**          | Replaces the old weighted-sum, which was unreliable because each stream's score lives on a different scale. RRF works on ranks, not scores. |
| **RL stream (Stream 4)**            | A linear contextual bandit with online SGD — completes the four-paper synthesis (RETECS was previously not represented in code). |
| **Multi-seed evaluation**           | `--seeds N` runs the full experiment N times. The report shows mean ± std and Wilcoxon signed-rank p-values vs each baseline. |
| **LightGBM-rank baseline**          | Modern learning-to-rank baseline so the SmartTest lift is benchmarked against a strong single-model competitor, not just RF. |
| **Defects4J loader**                | New dataset family (real-bug benchmark). See *Datasets* below. |
| **LLM-based semantic stream**       | Replaced TF-IDF with `sentence-transformers/all-MiniLM-L6-v2` dense embeddings (384-dim, pre-trained on ~1B sentence pairs). Test names go through a neural encoder that knows `calculate ≈ calculation` and `verify ≈ test`, so semantically-equivalent tests cluster together even with no shared tokens. Disk-cached for sub-millisecond per-cycle cost after warmup. |

## Datasets used

| Kind     | Dataset            | Source repo | Rows   |
|----------|--------------------|-------------|--------|
| RT-CI    | `rtci:codec`       | `RT-CI/`    | 3 171  |
| RT-CI    | `rtci:compress`    | `RT-CI/`    | 10 742 |
| RT-CI    | `rtci:imaging`     | `RT-CI/`    | 4 892  |
| RT-CI    | `rtci:io`          | `RT-CI/`    | 5 318  |
| RT-CI    | `rtci:lang`        | `RT-CI/`    | 11 240 |
| RT-CI    | `rtci:math`        | `RT-CI/`    | 3 930  |
| RETECS   | `retecs:paintcontrol` | `RETECS/DATA/` | 25 595 |
| RETECS   | `retecs:iofrol`    | `RETECS/DATA/` | 32 261 |
| Defects4J| `defects4j:Lang`, `Math`, `Time`, `Closure`, `Chart` | (optional, see below) | varies |

`./setup.sh` copies RT-CI / RETECS automatically from the sibling project folders.

### Adding Defects4J — one-shot setup

Defects4J is the de-facto real-bug benchmark in software-testing
research. SmartTest ships with a one-line extractor that pulls
trigger-test data directly from the Defects4J GitHub repo. You **don't
need to install Defects4J or run any Java** — we use the static metadata
that's bundled with the framework.

```bash
./tools/setup_defects4j.sh
```

That clones Defects4J (~50 MB, just the framework metadata, not the
project sources) and writes `data/datasets/defects4j_<Project>.csv` for
the default projects: `Lang`, `Math`, `Time`, `Cli`, `Csv`. Then run:

```bash
./run.sh --seeds 10
```

…and SmartTest will pick up the Defects4J datasets automatically alongside
the existing RT-CI / RETECS datasets.

Custom project list:
```bash
./tools/setup_defects4j.sh Lang Math Closure Chart
```

Manual extraction (if you already have a Defects4J checkout):
```bash
python tools/defects4j_to_csv.py \
    --d4j-path /path/to/defects4j \
    --projects Lang Math Time \
    --output-dir data/datasets/
```

**Format** (auto-handled by the loader): each `bug_id` is treated as one
CI cycle. `verdict` is 1 if the test catches that bug (triggers it on
the buggy version), 0 otherwise. The test pool per cycle is the union
of triggering tests plus relevant tests across the project.

If the file is absent, SmartTest silently skips that dataset.

## Baselines

| Baseline              | Inspired by      | What it does                                |
|-----------------------|------------------|---------------------------------------------|
| `random`              | —                | Random order (chance level).                |
| `sorted_failure_rate` | RETECS (pure)    | Rank by rolling historical failure rate.    |
| `rf_only`             | RT-CI            | Random Forest on all features (no ensemble).|
| `greedy`              | AGA              | Greedy over historical failure signatures.  |
| `lightgbm_rank`       | RT-CI / DeepOrder| LightGBM lambdarank, no other streams.      |
| **SmartTest**         | **this repo**    | 4-stream RRF ensemble + feedback + drift.   |

## Repo layout

```
SmartTest/
├── setup.sh              ← 1) run this first
├── run.sh                ← 2) then this
├── requirements.txt
├── data/
│   ├── prepare_data.py   # pulls CSVs from RT-CI/ + RETECS/
│   └── datasets/         # populated by prepare_data.py
├── src/smarttest/
│   ├── features.py       # feature extraction + rolling history
│   ├── stream1_ml.py     # LightGBM lambdarank + RF + MLP
│   ├── stream2_semantic.py   # Sentence-transformer dense embeddings (TF-IDF fallback)
│   ├── stream3_greedy.py     # AGA-style greedy
│   ├── stream4_rl.py     # RETECS-style contextual bandit
│   ├── ensemble.py       # RRF + adaptive weighted fusion
│   ├── drift.py          # Page-Hinkley drift detector
│   ├── feedback.py       # orchestrator (the "brain")
│   ├── data_loader.py    # RT-CI + RETECS + Defects4J loaders
│   ├── baselines.py      # 5 baselines (incl. lightgbm_rank)
│   └── metrics.py        # APFD / NAPFD
├── experiments/
│   ├── run_experiment.py  # main runner (multi-seed aware)
│   └── generate_report.py # builds HTML + plots + Wilcoxon table
└── results/              # auto-populated
    ├── logs/             # per-cycle CSVs (one file per seed × dataset × method)
    ├── figures/          # PNGs incl. seed_distribution.png
    ├── all_summaries.json
    ├── comparison_table.csv
    ├── SmartTest_Report.md
    └── SmartTest_Report.html
```

## CLI options

```bash
# Run on specific datasets
./run.sh --datasets rtci:io rtci:lang retecs:paintcontrol

# Smoke test
./run.sh --quick

# Cap cycles
./run.sh --max-cycles 200

# Skip baselines (SmartTest only)
./run.sh --skip-baselines

# 10-seed run with mean ± std + Wilcoxon p-values
./run.sh --seeds 10

# Ablations
./run.sh --fusion weighted   # use legacy weighted-sum instead of RRF
./run.sh --no-rl             # disable Stream 4
./run.sh --no-lightgbm       # disable LightGBM in Stream 1
```

## What SmartTest actually does (per cycle)

1. **Extract features** — rolling failure rate, duration, code metrics, time since last failure, etc.
2. **Stream 1 (ML)** produces a ranking score from LightGBM lambdarank (+ RF/MLP blend).
3. **Stream 2 (Semantic)** embeds each test's name into a 384-dim vector using a pre-trained sentence-transformer (`all-MiniLM-L6-v2`) and scores by cosine similarity to recently-failing test names. Embeddings are cached on disk so per-cycle cost is essentially zero after the one-time warmup. Falls back to TF-IDF if `sentence-transformers` isn't installed.
4. **Stream 3 (Greedy)** picks tests greedily to maximize new-failure-pattern coverage.
5. **Stream 4 (RL)** scores tests via a linear contextual bandit; updates online from cycle reward.
6. **Adaptive RRF Ensemble** fuses the four rankers using ranks (k = 60), with weights learned from which stream ranked recent failures best.
7. Tests execute in priority order → we collect verdicts.
8. **Feedback loop** — accumulate training data, periodically retrain LightGBM/RF/MLP, update history/context, RL online SGD, adjust ensemble weights.
9. **Drift detection** (Page-Hinkley) monitors APFD; when it degrades systematically → full retrain + RL reset + weight reset.

## Reproducing paper-quality numbers

```bash
./run.sh --seeds 10
```

Runs each dataset 10 times with seeds 1…10. The final report includes:

- Mean ± std APFD per (dataset × method)
- Global mean ± std per method
- Wilcoxon signed-rank p-value for SmartTest vs each baseline (paired by seed)
- Box-plot of per-seed global mean APFD
- Statistical-significance verdicts (p < 0.05 = significant lift)

## License

Research / thesis use. Author: Kapil Rawat.
