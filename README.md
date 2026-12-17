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

Standard retrieval returns the five most relevant documents, even when all five rest on the
same source. Provenance-aware retrieval takes 20 candidates and greedily selects five that
maximize relevance **plus the share of each candidate's roots not yet covered**. Documents
that merely restate evidence you already have earn no bonus.

This is a maximum-coverage selection over evidence provenance, related in spirit to
Maximal Marginal Relevance but diversifying by *where evidence came from* rather than by
surface text.

**It does not work as well as MMR.** At round 5 it reaches a laundering ratio of 3.19
against MMR's 1.59, and grounding of 0.63 against MMR's 0.81. MMR rewards different
wording, and because AI reports converge on similar phrasing that incidentally pulls human
abstracts back into the retrieved set (47% AI-retrieved against 96% for this method). The
one measure where provenance tracking clearly wins is retraction: after a source is
removed it retains 41% of that source's reach, against 57% for BM25.

## Quickstart

```bash
pip install -e ".[dev]"
python -m pytest                      # 38 tests, no GPU required
python scripts/run_pilot.py --engine mock --n-claims 20 --out-dir runs/smoke
python scripts/run_pilot.py --engine vllm --model Qwen/Qwen2.5-7B-Instruct   # real run

python scripts/sweep_lambda.py --engine vllm   # choose lambda and the relevance floor
python scripts/run_main.py --all --n-claims 150 --n-canaries 8 \
       --lam 0.1 --min-rel 0.25 \
       --engine vllm --model Qwen/Qwen2.5-7B-Instruct       # main run, resumable
python scripts/score_alce.py --run-dir runs/main            # the headline comparison
python scripts/score_phantom.py --run-dir runs/main         # unread citations
python scripts/run_retraction.py --engine vllm --retract-at 3   # RQ4
```

On Colab, open `notebooks/run_experiments.ipynb`.

- **A100, used for the main experiments. The final retraction experiment was conducted on an NVIDIA L4.** `pip install vllm==0.33.0`, then pass
  `--engine vllm --model Qwen/Qwen2.5-7B-Instruct`. A 40 GB A100 is enough and an 80 GB one
  is faster. One condition across 3 seeds and 6 rounds takes about 3 to 4 minutes.
  The second model family used `--model microsoft/Phi-3.5-mini-instruct --out-dir runs/model2`.
- **Free T4.** `--engine hf --model Qwen/Qwen2.5-3B-Instruct`. Smaller model, no vLLM, slower.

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
  alce.py         ALCE-style citation precision and recall, faithful-but-ungrounded
scripts/
  run_pilot.py      Small early run, 50 claims and 3 rounds
  run_main.py       The main run, one condition per invocation, resumable
  run_retraction.py Plant a canary, remove it mid-run, measure what survives
  sweep_lambda.py   Grid over lambda and the relevance floor
  score_alce.py     ALCE scoring over a finished run (needs a GPU)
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
runs/model2/      The same three conditions on Phi-3.5-mini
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

`notebooks/colab_session.ipynb` is the real Colab session on an A100, with outputs saved:
the test run, the parameter sweeps, the main run, the ALCE scoring, the retraction
experiment and the second model family, including the errors hit along the way.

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

From a graduate data mining project at the CUNY Graduate Center (CSC 84040). The main
experiments are complete: 10 conditions x 150 claims x 3 seeds x 6 rounds = 27,000 agent
reports on Qwen2.5-7B, replicated on a second model family with Phi-3.5-mini. 38 tests
pass without a GPU.

Generative AI (Claude, Anthropic) was used as a coding and writing assistant on this
project. The research questions, metrics, experimental design and all decisions about what
to run are my own, and every number comes from my own runs.
