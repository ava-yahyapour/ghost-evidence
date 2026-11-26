# Ghost Evidence

**Measuring replication laundering in research agents.**

When a research agent cites another agent's report, the citation looks like independent
support — even when both trace back to a single abstract, or to nothing at all. This
repository measures how fast that happens, and tests a retrieval method that stops it.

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

## The fix: provenance-aware retrieval

Standard retrieval returns the five most relevant documents, even when all five rest on the
same source. Provenance-aware retrieval takes 20 candidates and greedily selects five that
maximize relevance **plus the share of each candidate's roots not yet covered**. Documents
that merely restate evidence you already have earn no bonus.

This is a maximum-coverage selection over evidence provenance — related in spirit to
Maximal Marginal Relevance, but diversifying by *where evidence came from* rather than by
surface text.

## Quickstart

```bash
pip install -e ".[dev]"
python -m pytest                      # 24 tests, no GPU required
python scripts/run_pilot.py --engine mock --n-claims 20 --out-dir runs/smoke
python scripts/run_pilot.py --engine vllm --model Qwen/Qwen2.5-7B-Instruct   # real run

python scripts/sweep_lambda.py --engine vllm   # choose lambda and the relevance floor
python scripts/run_main.py --all --lam 0.25 --min-rel 0.5   # main run, resumable
python scripts/score_alce.py --run-dir runs/main            # the headline comparison
python scripts/run_retraction.py --engine vllm --retract-at 3   # RQ4
```

On Colab, open `notebooks/pilot_colab.ipynb`. On a free T4, use
`--engine hf --model Qwen/Qwen2.5-3B-Instruct`.

Each run writes `summary.csv` (means with 95% confidence intervals), `pilot_figure.png`,
`go_no_go.txt`, and one JSONL file per condition, seed and generation. Runs resume from
saved generations; every model call is cached by prompt, model and seed.

## Conditions

| Condition | What it does |
| --- | --- |
| `no_feedback` | Reports never re-enter the corpus (floor) |
| `bm25` | Standard BM25 retrieval, reports fed back |
| `dense` | Embedding retrieval; Dai et al. predict it launders more than BM25 |
| `prov_oracle` | Provenance-aware selection using logged citations |
| `prov_realistic` | Provenance reconstructed from report text, as a deployed system must |
| `prov_unnormalized` | Raw-count coverage bonus, the form that keeps the greedy guarantee |
| `mmr` | Maximal Marginal Relevance: variety by wording, not by evidence |
| `minhash` | Near-duplicate removal before selection |
| `source_filter` | Agent-written documents blocked outright |
| `no_citations` | Ablation: reports rejoin the corpus with citation markers stripped |

PaperQA2 is wired in `paperqa_agent.py` as a second agent scaffold. That adapter is
untested against a live install; run `verify_adapter()` before trusting it.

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
scripts/run_pilot.py
notebooks/pilot_colab.ipynb
tests/
```

## Background

- Chen et al., [Spiral of Silence](https://aclanthology.org/2024.acl-long.798) (ACL 2024) —
  LLM text fed back into a retrieval corpus displaces human text. Measures what is
  retrieved, not whether citations remain independently grounded.
- [Dead Science Walking](https://arxiv.org/abs/2606.04220) (ICML 2026) — defines
  replication laundering and ghost evidence accumulation, and calls for empirical measurement.
- Dai et al., [Neural Retrievers are Biased Towards LLM-Generated Content](https://arxiv.org/abs/2310.20501v3)
  (KDD 2024) — predicts dense retrieval should launder more than BM25.
- Wadden et al., [SciFact](https://aclanthology.org/2020.emnlp-main.609) (EMNLP 2020) — the corpus.
- Gao et al., [ALCE](https://arxiv.org/abs/2305.14627) (EMNLP 2023) — standard citation
  evaluation, which scores a laundered citation as correct.

## Status

Research code under active development, from a graduate data mining project at the CUNY
Graduate Center. Metrics and the pilot protocol are implemented and tested; main
experiments are in progress.
