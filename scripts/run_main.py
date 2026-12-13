"""The main experiment, run one condition at a time so a disconnect costs almost nothing.

Free Colab takes the GPU back without warning. The full experiment is a few
hours, so running it as one job means a disconnect at the ninety minute mark
loses ninety minutes. This script runs one condition per invocation instead, and
every round is written to disk as it finishes, so a restart picks up exactly
where it stopped. Nothing is ever recomputed.

Run them one after another. Each prints what is left to do.

    python scripts/run_main.py --condition bm25
    python scripts/run_main.py --condition no_feedback
    python scripts/run_main.py --condition prov_oracle --lam 0.25 --min-rel 0.5
    ...

Or let it work through everything it has not done yet, which is safe to re-run
after a disconnect:

    python scripts/run_main.py --all

Use the lambda and min-rel that sweep_lambda.py chose. The defaults here are the
pilot's, which are known to be wrong.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ghost_evidence.analyze import go_no_go, per_report_table, plot_pilot, summarize
from ghost_evidence.data import download_scifact, load_claims, load_corpus, make_canaries, select_claims
from ghost_evidence.llm import make_engine
from ghost_evidence.loop import CONDITIONS, RunConfig, run


def done_marker(out: Path, condition: str, seeds, generations) -> bool:
    """A condition is finished when every (seed, generation) file exists."""
    return all((out / condition / f"seed{s}" / f"gen{g}.jsonl").exists()
               for s in seeds for g in range(generations))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", default="vllm", choices=["vllm", "hf", "mock"])
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")

    p.add_argument("--dtype", default="auto",

                       help="half on a free T4, which has no bfloat16; auto elsewhere")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--out-dir", default="runs/main")
    p.add_argument("--condition", default=None, help="one condition; omit with --all")
    p.add_argument("--all", action="store_true", help="work through every condition not yet done")
    p.add_argument("--conditions", nargs="+", default=CONDITIONS)
    p.add_argument("--n-claims", type=int, default=150)
    p.add_argument("--n-canaries", type=int, default=8)
    p.add_argument("--generations", type=int, default=6)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--keep-top", type=int, default=1)
    p.add_argument("--min-rel", type=float, default=0.0)
    p.add_argument("--analyze-only", action="store_true")
    a = p.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    data_dir = Path(a.data_dir) if a.data_dir else download_scifact("data")
    corpus = load_corpus(data_dir)
    claims = select_claims(load_claims(data_dir), a.n_claims)
    canary_docs, canaries = make_canaries(claims, {d.id: d for d in corpus}, a.n_canaries)
    (out / "claims.json").write_text(json.dumps([c.__dict__ for c in claims], indent=1))
    (out / "canaries.json").write_text(json.dumps([c.__dict__ for c in canaries], indent=1))
    (out / "run_info.json").write_text(json.dumps({
        "engine": a.engine, "model": a.model if a.engine != "mock" else "mock",
        "n_claims": a.n_claims, "n_canaries": a.n_canaries, "generations": a.generations,
        "seeds": a.seeds, "lam": a.lam, "keep_top": a.keep_top, "min_rel": a.min_rel,
    }, indent=1))

    todo = [a.condition] if a.condition else list(a.conditions)
    if not a.analyze_only:
        engine = make_engine(a.engine, a.model, cache_path=str(out / "llm_cache.sqlite"), dtype=a.dtype)
        for cond in todo:
            if done_marker(out, cond, a.seeds, a.generations):
                print(f"[skip] {cond} is already complete")
                continue
            print(f"\n=== {cond} ===")
            t0 = time.time()
            cfg = RunConfig(out_dir=str(out), conditions=[cond], seeds=a.seeds,
                            generations=a.generations, k=a.k, lam=a.lam,
                            keep_top=a.keep_top, min_rel=a.min_rel)
            run(cfg, engine, corpus, claims, canary_docs, canaries)
            print(f"[done] {cond} in {(time.time() - t0) / 60:.1f} min")
            if not a.all and a.condition:
                break

    remaining = [c for c in a.conditions if not done_marker(out, c, a.seeds, a.generations)]
    if remaining:
        print(f"\nStill to run: {', '.join(remaining)}")
        print("Re-run this script with --all to continue. Nothing already done is repeated.")
        return

    print("\nAll conditions complete. Analysing.")
    df = per_report_table(out, corpus, claims, canary_docs, canaries)
    df.to_csv(out / "per_report.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / "summary.csv", index=False)
    plot_pilot(summary, str(out / "main_figure.png"))
    checks = go_no_go(summary)
    (out / "go_no_go.txt").write_text(
        "\n".join(f"[{'PASS' if ok else 'FAIL'}] {name}: {val}" for name, val, ok in checks))
    print(summary.to_string(index=False))
    print(f"\nWritten to {out}. Next: python scripts/score_alce.py --run-dir {out}")


if __name__ == "__main__":
    main()
