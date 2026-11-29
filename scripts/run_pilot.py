"""Run the pilot end to end: data, generations, metrics, figure, go/no-go.

Examples:
  python scripts/run_pilot.py --engine mock --n-claims 20 --out-dir runs/smoke
  python scripts/run_pilot.py --engine vllm --model Qwen/Qwen2.5-7B-Instruct
  python scripts/run_pilot.py --engine hf --model Qwen/Qwen2.5-3B-Instruct     # free Colab T4
"""

import argparse
import json
from datetime import datetime, timezone
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ghost_evidence.analyze import go_no_go, per_report_table, plot_pilot, summarize  # noqa: E402
from ghost_evidence.data import download_scifact, load_claims, load_corpus, make_canaries, select_claims  # noqa: E402
from ghost_evidence.llm import make_engine  # noqa: E402
from ghost_evidence.loop import RunConfig, run  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", default="vllm", choices=["vllm", "hf", "mock"])
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")

    p.add_argument("--dtype", default="auto",

                       help="half on a free T4, which has no bfloat16; auto elsewhere")
    p.add_argument("--data-dir", default="", help="folder with corpus.jsonl; downloaded if empty")
    p.add_argument("--out-dir", default="runs/pilot")
    p.add_argument("--n-claims", type=int, default=50)
    p.add_argument("--n-canaries", type=int, default=2)
    p.add_argument("--generations", type=int, default=3)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--conditions", nargs="+", default=["no_feedback", "bm25", "prov_oracle"])
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--keep-top", type=int, default=1)
    p.add_argument("--min-rel", type=float, default=0.0)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--temperature", type=float, default=0.7)
    a = p.parse_args()

    data_dir = Path(a.data_dir) if a.data_dir else download_scifact("data")
    corpus = load_corpus(data_dir)
    claims = select_claims(load_claims(data_dir), a.n_claims)
    canary_docs, canaries = make_canaries(claims, {d.id: d for d in corpus}, a.n_canaries)
    print(f"{len(corpus)} abstracts, {len(claims)} claims, {len(canaries)} canaries")

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "claims.json").write_text(json.dumps([c.__dict__ for c in claims], indent=1))
    (out / "canaries.json").write_text(json.dumps([c.__dict__ for c in canaries], indent=1))

    engine = make_engine(a.engine, a.model, cache_path=str(out / "llm_cache.sqlite"), dtype=a.dtype)
    cfg = RunConfig(out_dir=str(out), conditions=a.conditions, seeds=a.seeds,
                    generations=a.generations, k=a.k, temperature=a.temperature,
                    lam=a.lam, keep_top=a.keep_top, min_rel=a.min_rel)

    # Record which model produced this folder. The pilot's config.json did not, so the
    # run could not say what generated it without going back to the shell history.
    (out / "run_info.json").write_text(json.dumps({
        "engine": a.engine,
        "model": a.model if a.engine != "mock" else "mock",
        "n_claims": a.n_claims,
        "n_canaries": a.n_canaries,
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=1))

    run(cfg, engine, corpus, claims, canary_docs, canaries)

    df = per_report_table(out, corpus, claims, canary_docs, canaries)
    df.to_csv(out / "per_report.csv", index=False)
    summary = summarize(df)
    summary.to_csv(out / "summary.csv", index=False)
    plot_pilot(summary, str(out / "pilot_figure.png"))

    cols = ["condition", "generation", "parse_ok", "correct", "ai_citation_share",
            "laundering_ratio", "ghost_rate", "grounded", "canary_mentions"]
    print("\nSummary (means; 95% CIs are in summary.csv):")
    print(summary[cols].round(3).to_string(index=False))
    print("\nGo/no-go checks:")
    lines = []
    for name, value, passed in go_no_go(summary):
        v = f"{value:.3f}" if isinstance(value, float) else str(value)
        line = f"  [{'PASS' if passed else 'FAIL'}] {name}: {v}"
        print(line)
        lines.append(line)
    (out / "go_no_go.txt").write_text("\n".join(lines) + "\n")
    print(f"\nSaved: {out / 'summary.csv'}, {out / 'pilot_figure.png'}, {out / 'go_no_go.txt'}")


if __name__ == "__main__":
    main()
