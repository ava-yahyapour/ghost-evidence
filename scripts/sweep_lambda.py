"""Sweep lambda for provenance-aware retrieval, and show the trade-off it controls.

The pilot ran with lambda fixed at 1.0 and no relevance floor. Because the
relevance term never exceeds 1, a full novelty bonus of 1.0 was worth as much as
the entire relevance range, so a weakly matching document with fresh roots beat
the correct paper once that paper's root was already covered. Grounding fell from
0.86 to 0.26 and the gold abstract stopped being retrieved in 46 of 50 claims.

This script runs the same claims at several values of lambda, with and without
the relevance floor, and prints laundering ratio against grounding for each. The
value to pick is the lowest laundering ratio that does not cost grounding.

Usage:
    python scripts/sweep_lambda.py --engine mock --n-claims 20
    python scripts/sweep_lambda.py --engine vllm --model Qwen/Qwen2.5-7B-Instruct
"""

import argparse
import csv
import json
from pathlib import Path

from ghost_evidence.analyze import per_report_table, summarize
from ghost_evidence.data import (download_scifact, load_claims, load_corpus,
                                 make_canaries, select_claims)
from ghost_evidence.llm import make_engine
from ghost_evidence.loop import RunConfig, run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", default="mock", choices=["vllm", "hf", "mock"])
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")

    p.add_argument("--dtype", default="auto",

                       help="half on a free T4, which has no bfloat16; auto elsewhere")
    p.add_argument("--data-dir", default=None,
                   help="downloads SciFact when omitted")
    p.add_argument("--out-dir", default="runs/sweep")
    p.add_argument("--n-claims", type=int, default=50)
    p.add_argument("--n-canaries", type=int, default=2)
    p.add_argument("--generations", type=int, default=3)
    p.add_argument("--lams", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    p.add_argument("--keep-tops", type=int, nargs="+", default=[0, 1])
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)      # the cache file is opened inside it
    data_dir = Path(args.data_dir) if args.data_dir else download_scifact("data")
    corpus = load_corpus(data_dir)
    claims = select_claims(load_claims(data_dir), args.n_claims)
    canary_docs, canaries = make_canaries(claims, {d.id: d for d in corpus}, args.n_canaries)
    engine = make_engine(args.engine, args.model, cache_path=f"{args.out_dir}/llm_cache.sqlite", dtype=args.dtype)

    rows = []
    for keep_top in args.keep_tops:
        for lam in args.lams:
            tag = f"lam{lam}_keep{keep_top}"
            cfg = RunConfig(
                out_dir=f"{args.out_dir}/{tag}",
                conditions=["prov_oracle"],
                seeds=[0],
                generations=args.generations,
                lam=lam,
                keep_top=keep_top,
            )
            print(f"\n=== lambda={lam} keep_top={keep_top} ===")
            run(cfg, engine, corpus, claims, canary_docs, canaries)
            table = per_report_table(cfg.out_dir, corpus, claims, canary_docs, canaries)
            last = table[table["generation"] == args.generations - 1]
            if last.empty:
                continue
            rows.append({
                "lam": lam,
                "keep_top": keep_top,
                "laundering_ratio": last["laundering_ratio"].mean(),
                "grounded": last["grounded"].astype(bool).mean(),
                "citations_per_report": last["n_cited"].mean(),
                "reports_citing_nothing": int((last["n_cited"] == 0).sum()),
            })

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "sweep.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\nlambda  keep_top  laundering  grounded  cites/report  silent reports")
    for r in rows:
        print(f"{r['lam']:>6}  {r['keep_top']:>8}  {r['laundering_ratio']:>10.3f}  "
              f"{r['grounded']:>8.2f}  {r['citations_per_report']:>12.2f}  {r['reports_citing_nothing']:>14}")
    print(f"\nWritten to {out / 'sweep.csv'}")
    print("Pick the lowest laundering ratio whose grounding stays near the BM25 level (0.84).")


if __name__ == "__main__":
    main()
