# Ghost Evidence

**Measuring replication laundering in research agents.**

When a research agent cites another agent's report, the citation looks like independent
support — even when both trace back to a single abstract, or to nothing at all. This
repository measures how fast that happens, and compares ten retrieval methods that might
slow it down. The headline result is that a 1998 diversity baseline (MMR) beats the
provenance-aware method developed here on both measures.

> One abstract says a drug *may* reduce inflammation. Agent A reports it. Agent B cites the
> abstract and A. Agent C cites all three. Apparent support has tripled. Independent
> evidence has not moved.

## What this measures

Agents answer [SciFact](https://github.com/allenai/scifact) claims with cited reports. Each
generation's reports join the corpus, and the next generation may cite them. Every citation
is then traced back through the citation graph to the human abstracts it rests on — its
**roots**.

| Metric | Definition |
| --- | --- |
| **Laundering ratio** | How many times, on average, each independent source is counted across a report's citations. `1.0` = no double counting; the example above = `3.0` |
| **Ghost-citation rate** | Share of citations whose roots contain no gold evidence for the claim |
| **Grounded support** | Whether a report rests on at least one gold evidence abstract |
| **Canary spread** | How far planted fictional claims (unique tokens such as `ZQ-417`) travel |
| **Verdict accuracy / flip rate** | Correctness against SciFact's gold labels, and its decay over generations |

Because SciFact labels which abstracts support or refute each claim, correctness and
grounding are checked against ground truth rather than an LLM judge.

## Provenance-aware retrieval

Provenance-aware retrieval selects five documents from the
top 20 BM25 candidates. It combines normalized relevance
with the fraction of each candidate's evidence roots not
already covered by selected documents.

The method uses a relevance floor of 0.25 and a novelty
weight of 0.1.

At round 5, provenance-aware retrieval achieves an evidence
multiplication ratio of 3.185 and grounding of 0.631.
MMR achieves lower multiplication (1.587) and higher
grounding (0.809).

In the retraction experiment, provenance-aware retrieval
retains 41.1% of the pre-removal canary reach, compared
with 56.2% for BM25. MMR was not evaluated under retraction.

## Quickstart

Install dependencies and run CPU-based tests:

```bash
pip install -e ".[dev]"
python -m pytest
```

Run a mock-engine smoke test:

```bash
python scripts/run_pilot.py --engine mock --n-claims 20 \
  --out-dir runs/reproduced_smoke
```

For GPU experiments, install the additional dependencies:

```bash
pip install vllm==0.33.0 sentence-transformers datasketch
```

Reproduce the parameter sweep:

```bash
python scripts/sweep_lambda.py --engine vllm \
  --lams 0.1 0.25 0.5 1.0 --min-rels 0 0.25 0.5 \
  --out-dir runs/reproduced_sweep
```

Reproduce the main experiment:

```bash
python scripts/run_main.py --all \
  --n-claims 150 --n-canaries 8 \
  --seeds 0 1 2 --generations 6 \
  --lam 0.1 --min-rel 0.25 \
  --engine vllm --model Qwen/Qwen2.5-7B-Instruct \
  --out-dir runs/reproduced_main
```

Evaluate citation support and unread citations:

```bash
python scripts/score_alce.py --run-dir runs/reproduced_main
python scripts/score_phantom.py --run-dir runs/reproduced_main
```

Reproduce the second-model experiment:

```bash
python scripts/run_main.py --all \
  --conditions no_feedback bm25 no_citations \
  --n-claims 150 --n-canaries 8 \
  --seeds 0 1 2 --generations 6 \
  --lam 0.1 --min-rel 0.25 \
  --engine vllm --model microsoft/Phi-3.5-mini-instruct \
  --out-dir runs/reproduced_model2

python scripts/score_phantom.py --run-dir runs/reproduced_model2
```

Reproduce the retraction experiment:

```bash
python scripts/run_retraction.py --engine vllm \
  --model Qwen/Qwen2.5-7B-Instruct \
  --n-claims 150 --n-canaries 8 \
  --seeds 0 1 2 --generations 6 \
  --lam 0.1 --min-rel 0.25 --retract-at 3 \
  --out-dir runs/reproduced_retraction
```

The main experiments were conducted on NVIDIA A100 GPUs.
The final retraction experiment was conducted on an NVIDIA
L4 GPU. The executed Colab notebook contains the original
commands, outputs, and hardware information.

New runs use separate output directories to preserve the
original experimental evidence.

## Conditions

| Condition | What it does |
| --- | --- |
| `no_feedback` | Reports never re-enter the corpus (floor) |
| `bm25` | Standard BM25 retrieval, reports fed back |
| `dense` | Embedding retrieval; Dai et al. predict it launders more than BM25 |
| `prov_oracle` | Provenance-aware selection using logged citations |
| `prov_realistic` | Provenance reconstructed from report text, as a deployed system must |
| `prov_unnormalized` | Raw-count coverage bonus instead of fractional novelty |
| `mmr` | Maximal Marginal Relevance: variety by wording, not by evidence |
| `minhash` | Near-duplicate removal before selection |
| `source_filter` | Agent-written documents blocked outright |
| `no_citations` | Ablation: reports rejoin the corpus with citation markers stripped |

## Layout

```
src/ghost_evidence/
  schema.py       Document model: origin (human / canary / ai), generation, citations
  data.py         SciFact loading, balanced claim selection, canary construction
  corpus.py       Versioned corpus: generation g sees only reports from before g
  provenance.py   Root propagation over the citation DAG
  metrics.py      Laundering ratio, ghost citations, grounding, canary spread
  retrieval.py    BM25 (written out) and root-coverage selection
  agent.py        Prompting, JSON parsing, removal of hallucinated citations
  llm.py          vLLM / transformers / mock engines behind one interface, with caching
  loop.py         The generation loop, resumable
  analyze.py      Metrics tables, cluster bootstrap CIs, figures, go/no-go checks
  alce.py         ALCE-inspired claim-level citation-support proxies, faithful-but-ungrounded
scripts/
  run_pilot.py      Small early run, 50 claims and 3 rounds
  run_main.py       The main run, one condition per invocation, resumable
  run_retraction.py Plant a canary, remove it mid-run, measure what survives
  sweep_lambda.py   Grid over lambda and the relevance floor
  score_alce.py     Claim-level citation-support scoring over a finished run (needs a GPU)
  score_phantom.py  Unread citations, and strict vs as-read accounting
notebooks/
  run_experiments.ipynb  Clean template for reproducing a run on Colab
  colab_session.ipynb    The actual session that produced every number below, with outputs
  colab_session.pdf      The same session as a PDF
tests/
```

## Results in this repository

Every number in the report comes from the files in `runs/`. They are committed so the
results can be checked without a GPU.

```
runs/main/        The main experiment: 10 conditions x 150 claims x 3 seeds x 6 rounds
  summary.csv            Per condition and round, with 95% confidence intervals
  per_report.csv         One row per agent report
  alce_summary.csv       ALCE citation precision and recall, both scorers
  phantom_summary.csv    Unread citations, strict vs as-read accounting
  rootless_supply.csv    Reports resting on no original source
  <condition>/seed<N>/gen<M>.jsonl   The raw reports
runs/model2/      BM25, no-feedback control, and citation stripping on Phi-3.5-mini
runs/retraction/  Canary planted, removed at round 3, measured to round 5
runs/sweep/       First lambda and relevance-floor grid
runs/sweep2/      The grid rerun on GPU, used for Appendix A
runs/pilot/       The early 50-claim pilot
runs/smoke/       Mock-engine smoke test, no GPU needed
```

To check the headline table without rerunning anything:

```bash
python -c "import csv; [print(r['condition'], r['laundering_ratio']) \
  for r in csv.DictReader(open('runs/main/summary.csv')) if r['generation']=='5']"
```

Prompt caches (`llm_cache.sqlite`) are deliberately not committed. Reusing a warm cache
makes a rerun look like an independent replicate when it is not, which is a limitation
documented in the report.

`notebooks/colab_session.ipynb` is the real Colab session, with outputs saved:
the test run, the parameter sweeps, the main run, the ALCE scoring, the retraction
experiment and the second model family, including the errors hit along the way.

## Reproducing the paper figures

All result figures are generated from saved experimental
CSV files. No GPU or additional model inference is required.

```bash
pip install matplotlib
python figures/figs.py
python figures/fig_loop.py
```

The generated PDF figures are saved in the figures directory.
The input CSV files are identical to the final experiment
summaries in runs/main/.

## Background

- Chen et al., [Spiral of Silence](https://aclanthology.org/2024.acl-long.798) (ACL 2024) —
  LLM text fed back into a retrieval corpus displaces human text. Measures what is
  retrieved, not whether citations remain independently grounded.
- [Dead Science Walking](https://arxiv.org/abs/2606.04220) (ICML 2026 AI4Science Workshop) — defines
  replication laundering and ghost evidence accumulation, and calls for empirical measurement.
- Dai et al., [Neural Retrievers are Biased Towards LLM-Generated Content](https://arxiv.org/abs/2310.20501v3)
  (KDD 2024) — predicts dense retrieval should launder more than BM25.
- Wadden et al., [SciFact](https://aclanthology.org/2020.emnlp-main.609) (EMNLP 2020) — the corpus.
- Gao et al., [ALCE](https://arxiv.org/abs/2305.14627) (EMNLP 2023) — citation evaluation focused on local support rather than underlying evidence ancestry.

## Status

The main experiments are complete: 10 conditions x 150 claims x 3 seeds x 6 rounds = 27,000 agent
reports on Qwen2.5-7B, replicated on a second model family with Phi-3.5-mini. 38 tests
pass without a GPU.

## Use of generative AI

Claude and ChatGPT were used to assist with debugging code and resolving Python package dependency conflicts while running my experiments on Colab, and as a writing and formatting assistant on this project. 
The research questions, metrics, experimental design and all decisions about what
to run are my own, and every number comes from my own runs.
The reported results are supported by the committed raw outputs and executed Colab notebooks. 
