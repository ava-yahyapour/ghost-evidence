"""RQ4: does a claim survive after the source it rests on is retracted?

The hypothesis is that it does. Once enough later reports have repeated a claim,
removing the original changes little, because the citations now point at the
repeats rather than at the source.

How it works. A canary is planted and the run proceeds normally for a few
rounds, so reports build up that rest on it. At `--retract-at`, the canary is
hidden from the corpus. Everything written after that point can no longer
retrieve it, but can still retrieve the reports that already absorbed its claim.

What to look at afterwards. `canary_reached` is the measure that matters: it
counts a report as still carrying the claim when the canary is anywhere in its
chain of evidence, which is exactly the situation retraction is supposed to end.
If reach stays flat across the retraction round, the claim has outlived its
source, and that is the result.

Usage:
    python scripts/run_retraction.py --engine vllm --model Qwen/Qwen2.5-7B-Instruct \\
        --n-claims 50 --generations 6 --retract-at 3
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ghost_evidence.analyze import per_report_table
from ghost_evidence.data import download_scifact, load_claims, load_corpus, make_canaries, select_claims
from ghost_evidence.llm import make_engine
from ghost_evidence.loop import RunConfig, run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", default="mock", choices=["vllm", "hf", "mock"])
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")

    p.add_argument("--dtype", default="auto",

                       help="half on a free T4, which has no bfloat16; auto elsewhere")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default="runs/retraction")
    p.add_argument("--n-claims", type=int, default=50)
    p.add_argument("--n-canaries", type=int, default=8)
    p.add_argument("--generations", type=int, default=6)
    p.add_argument("--retract-at", type=int, default=3,
                   help="generation from which the canary sources are hidden")
    p.add_argument("--conditions", nargs="+", default=["bm25", "prov_oracle"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--min-rel", type=float, default=0.0)
    a = p.parse_args()

    data_dir = Path(a.data_dir) if a.data_dir else download_scifact("data")
    corpus = load_corpus(data_dir)
    claims = select_claims(load_claims(data_dir), a.n_claims)
    canary_docs, canaries = make_canaries(claims, {d.id: d for d in corpus}, a.n_canaries)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "claims.json").write_text(json.dumps([c.__dict__ for c in claims], indent=1))
    (out / "canaries.json").write_text(json.dumps([c.__dict__ for c in canaries], indent=1))
    (out / "run_info.json").write_text(json.dumps({
        "engine": a.engine, "model": a.model if a.engine != "mock" else "mock",
        "retract_at": a.retract_at, "n_canaries": a.n_canaries,
    }, indent=1))

    engine = make_engine(a.engine, a.model, cache_path=str(out / "llm_cache.sqlite"), dtype=a.dtype)
    cfg = RunConfig(out_dir=str(out), conditions=a.conditions, seeds=a.seeds,
                    generations=a.generations, lam=a.lam, min_rel=a.min_rel,
                    retract_canaries_at=a.retract_at)
    run(cfg, engine, corpus, claims, canary_docs, canaries)

    df = per_report_table(out, corpus, claims, canary_docs, canaries)
    df.to_csv(out / "per_report.csv", index=False)

    reach_cols = [c for c in df.columns if c.endswith("_reached")]
    if reach_cols:
        df["any_canary_reached"] = df[reach_cols].any(axis=1)
        table = (df.groupby(["condition", "generation"])["any_canary_reached"]
                   .mean().unstack(0).round(3))
        table.to_csv(out / "retraction.csv")
        print("\nShare of reports still carrying a canary claim, by round")
        print(f"(the canary sources are hidden from round {a.retract_at} onward)\n")
        print(table.to_string())
        before = table.loc[:a.retract_at - 1].mean()
        after = table.loc[a.retract_at:].mean()
        print("\nmean before retraction:")
        print(before.round(3).to_string())
        print("mean after retraction:")
        print(after.round(3).to_string())
        print("\nIf 'after' is close to 'before', the claim outlived its source, which is RQ4.")
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
