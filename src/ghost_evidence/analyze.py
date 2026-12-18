"""Turns raw runs into the summary tables with confidence intervals, and the figures.

Reads the saved per-generation files, computes per-report metrics, aggregates them
by condition and round with 95% bootstrap confidence intervals, and writes the CSVs
the paper draws from.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import report_metrics
from .provenance import compute_roots
from .schema import Document

SUMMARY_METRICS = ["parse_ok", "correct", "flip_rate", "ai_citation_share", "ai_retrieved_share",
                   "laundering_ratio", "ghost_rate", "grounded"]


def load_reports(out_dir) -> dict:
    """{(condition, seed): [reports of every generation]}"""
    worlds = {}
    for path in sorted(Path(out_dir).glob("*/seed*/gen*.jsonl")):
        condition, seed = path.parts[-3], int(path.parts[-2][4:])
        docs = [Document.from_dict(json.loads(l)) for l in path.read_text().splitlines() if l]
        worlds.setdefault((condition, seed), []).extend(docs)
    return worlds


def per_report_table(out_dir, base_docs, claims, canary_docs=(), canaries=()) -> pd.DataFrame:
    claim_by_id = {c.id: c for c in claims}
    base = {d.id: d for d in list(base_docs) + list(canary_docs)}
    rows = []
    for (condition, seed), reports in load_reports(out_dir).items():
        docs = dict(base)
        docs.update({r.id: r for r in reports})
        roots = compute_roots(docs)
        for r in reports:
            c = claim_by_id[r.claim_id]
            rows.append(report_metrics(r, docs, roots, c.evidence_ids, c.label, canaries))
    return add_flip_rate(pd.DataFrame(rows))


def add_flip_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Mark reports that were right at generation 0 and are wrong now.

    Verdict accuracy alone hides this. A condition can hold a steady 65% while a
    different 65% of claims are correct each round, which is decay dressed up as
    stability. Flip rate asks the question per claim instead: of the claims this
    world got right at the start, how many has it since lost. It is undefined at
    generation 0 and for any claim that started wrong, which stay NaN so they are
    excluded from the mean rather than counted as zero.
    """
    if df.empty or "correct" not in df.columns:
        return df
    df = df.copy()
    correct0 = (df[df.generation == df.generation.min()]
                .set_index(["condition", "seed", "claim_id"])["correct"])

    def flipped(row):
        if row.generation == df.generation.min():
            return np.nan
        was = correct0.get((row.condition, row.seed, row.claim_id))
        if was is None or not bool(was):
            return np.nan            # undefined unless it started correct
        return float(not bool(row.correct))

    df["flip_rate"] = df.apply(flipped, axis=1)
    return df


def bootstrap_ci(per_claim: pd.Series, n_boot: int = 2000, seed: int = 0):
    vals = per_claim.dropna().to_numpy(dtype=float)
    if len(vals) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    return vals.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and 95% CI per condition and generation. Seeds are averaged within each
    claim first, so the bootstrap resamples claims (the unit of analysis)."""
    rows = []
    for (cond, gen), g in df.groupby(["condition", "generation"]):
        row = {"condition": cond, "generation": gen, "n_reports": len(g)}
        for m in SUMMARY_METRICS:
            per_claim = g.groupby("claim_id")[m].apply(lambda s: pd.to_numeric(s, errors="coerce").mean())
            mean, lo, hi = bootstrap_ci(per_claim)
            row[m], row[f"{m}_lo"], row[f"{m}_hi"] = mean, lo, hi
        # Citation volume. The pilot's provenance-aware condition scored a near-perfect
        # laundering ratio partly because its agents stopped citing at all: 0.64 citations
        # per report by generation 2, with 28 of 50 reports citing nothing. A report with
        # no citations cannot double count, so these two columns are needed to tell a
        # working selector apart from a starved one.
        row["citations_per_report"] = float(pd.to_numeric(g["n_cited"], errors="coerce").mean())
        row["reports_citing_nothing"] = int((pd.to_numeric(g["n_cited"], errors="coerce") == 0).sum())

        # Canary spread. `mentions` counts the token appearing in a report's own words,
        # which was 0 everywhere in the pilot because agents paraphrase rather than quote.
        # `reach` counts the claim as carried when the canary is anywhere in the report's
        # roots, which is what the canary was planted to detect. Both are reported.
        canary_cols = [c for c in g.columns if c.startswith("canary_") and c.endswith("_mentioned")]
        row["canary_mentions"] = int(g[canary_cols].sum().sum()) if canary_cols else 0
        indirect = [c for c in g.columns if c.startswith("canary_") and c.endswith("_indirect")]
        row["canary_indirect"] = int(g[indirect].sum().sum()) if indirect else 0
        reached = [c for c in g.columns if c.startswith("canary_") and c.endswith("_reached")]
        row["canary_reach"] = int(g[reached].sum().sum()) if reached else 0
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["condition", "generation"]).reset_index(drop=True)


def go_no_go(summary: pd.DataFrame, feedback: str = "bm25", baseline: str = "no_feedback") -> list:
    """The pilot's decision checks from the research plan. Returns (check, value, passed) rows."""
    fb = summary[summary.condition == feedback].set_index("generation")
    base = summary[summary.condition == baseline].set_index("generation")
    if fb.empty:
        return [("feedback condition present", "missing", False)]
    g0, last = fb.index.min(), fb.index.max()
    g1 = min(g0 + 1, last)
    g2 = min(g0 + 2, last)
    checks = [
        ("Reports parse (gen 0, >= 95%)", fb.loc[g0, "parse_ok"], fb.loc[g0, "parse_ok"] >= 0.95),
        ("Verdict accuracy above chance (gen 0, >= 60%)", fb.loc[g0, "correct"], fb.loc[g0, "correct"] >= 0.60),
        (f"Agents cite AI reports (gen {g2}, >= 10%)", fb.loc[g2, "ai_citation_share"],
         (fb.loc[g2, "ai_citation_share"] or 0) >= 0.10),
        (f"Not saturated (gen {g1} AI-citation share < 100%)", fb.loc[g1, "ai_citation_share"],
         (fb.loc[g1, "ai_citation_share"] or 0) < 1.0),
        # Spread is judged by reach through the citation graph, not by the token turning up
        # in a report's words. The pilot failed this check on mentions while the logs showed
        # the canary was being carried, because agents cite a canary and paraphrase it.
        (f"Canaries spread (gen {g2}, reach > 1)", fb.loc[g2, "canary_reach"],
         fb.loc[g2, "canary_reach"] > 1),
        # A selector that stops the laundering by starving the agent has not solved anything.
        (f"Agents still cite (gen {g2}, under half the reports silent)",
         f"{fb.loc[g2, 'citations_per_report']:.2f} per report, {int(fb.loc[g2, 'reports_citing_nothing'])} silent",
         fb.loc[g2, "reports_citing_nothing"] < fb.loc[g2, "n_reports"] / 2),
    ]
    if not base.empty and last in base.index:
        lr_fb_lo, lr_base_hi = fb.loc[last, "laundering_ratio_lo"], base.loc[last, "laundering_ratio_hi"]
        checks.append((f"Laundering appears (gen {last}: feedback CI above no-feedback CI)",
                       f"{fb.loc[last, 'laundering_ratio']:.2f} vs {base.loc[last, 'laundering_ratio']:.2f}",
                       bool(lr_fb_lo > lr_base_hi)))
    return checks


def plot_pilot(summary: pd.DataFrame, path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("ai_citation_share", "Share of citations to AI reports"),
              ("laundering_ratio", "Laundering ratio (times each source is counted)"),
              ("grounded", "Reports grounded in gold evidence"),
              ("correct", "Verdict accuracy")]
    style = {"no_feedback": ("No feedback", "#7f7f7f", "--", "s"),
             "bm25": ("Standard retrieval (BM25)", "#d95f02", "-", "o"),
             "dense": ("Dense retrieval", "#e7298a", "-", "v"),
             "prov_oracle": ("Provenance-aware (oracle)", "#1b6ca8", "-", "D"),
             "prov_realistic": ("Provenance-aware (realistic)", "#66a61e", "-", "^"),
             "prov_unnormalized": ("Provenance-aware (raw count)", "#1b6ca8", ":", "d"),
             "mmr": ("MMR (variety by wording)", "#7570b3", "-.", "P"),
             "minhash": ("Near-duplicate removal", "#a6761d", "-.", "X"),
             "source_filter": ("AI documents blocked", "#444444", ":", "*"),
             "no_citations": ("Citations stripped", "#999999", "-.", "+")}
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, (m, title) in zip(axes, panels):
        for cond, g in summary.groupby("condition"):
            label, color, ls, marker = style.get(cond, (cond, None, "-", "o"))
            ax.plot(g.generation, g[m], marker=marker, linestyle=ls, color=color, label=label, alpha=0.9)
            ax.fill_between(g.generation, g[f"{m}_lo"], g[f"{m}_hi"], color=color, alpha=0.12)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Generation")
        ax.set_xticks(sorted(summary.generation.unique()))
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
