"""Score a finished run with ALCE-style citation checking, and find the contradiction.

This is the comparison the paper is built on. ALCE asks only whether each cited
document supports the sentence attached to it. My grounding measure asks what
that document itself rests on. If ALCE stays high while grounding falls, the
standard way of checking citations cannot see this problem, which is the whole
argument.

Runs both scorers by default: a small entailment model, which is close to what
ALCE really does, and a word-overlap stand-in that needs no download. Reporting
both shows the finding does not depend on which scorer you pick.

Usage:
    python scripts/score_alce.py --run-dir runs/main --scorer both
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from ghost_evidence.alce import faithful_but_ungrounded, lexical_supports, make_nli_scorer
from ghost_evidence.analyze import load_reports
from ghost_evidence.data import download_scifact, load_claims, load_corpus, select_claims
from ghost_evidence.provenance import compute_roots


def score(run_dir: Path, corpus, claims, supports, label: str) -> pd.DataFrame:
    by_claim = {c.id: c for c in claims}
    rows = []
    for (condition, seed), reports in load_reports(run_dir).items():
        docs = {d.id: d for d in list(corpus) + list(reports)}
        roots = compute_roots(docs)
        for r in reports:
            claim = by_claim.get(r.claim_id)
            if claim is None:
                continue
            out = faithful_but_ungrounded(r, claim, docs, roots, set(claim.evidence_ids),
                                          supports=supports)
            rows.append({"condition": condition, "seed": seed, "generation": r.generation,
                         "claim_id": r.claim_id, "scorer": label, **out})
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs/main")
    p.add_argument("--data-dir", default=None,
                   help="folder holding corpus.jsonl; found or downloaded when omitted")
    p.add_argument("--n-claims", type=int, default=None,
                   help="must match the run; read from claims.json when omitted")
    p.add_argument("--scorer", default="both", choices=["nli", "lexical", "both"])
    a = p.parse_args()

    run_dir = Path(a.run_dir)
    # SciFact unpacks into <dest>/data, so a bare 'data' is the wrong folder.
    # download_scifact returns the right one and downloads nothing if it is there.
    data_dir = Path(a.data_dir) if a.data_dir else download_scifact("data")
    corpus = load_corpus(data_dir)

    claims_file = run_dir / "claims.json"
    if claims_file.exists():
        from ghost_evidence.schema import Claim
        claims = [Claim(**c) for c in json.loads(claims_file.read_text())]
    else:
        claims = select_claims(load_claims(data_dir), a.n_claims or 50)

    frames = []
    if a.scorer in ("nli", "both"):
        nli = make_nli_scorer()
        if nli is None:
            print("transformers not installed, skipping the NLI scorer")
        else:
            print(f"scoring with {nli.model_name} on {nli.device}")
            frames.append(score(run_dir, corpus, claims, nli, "nli"))
    if a.scorer in ("lexical", "both"):
        frames.append(score(run_dir, corpus, claims, lexical_supports, "lexical"))

    if not frames:
        raise SystemExit("no scorer available")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(run_dir / "alce_per_report.csv", index=False)

    summary = (df.groupby(["scorer", "condition", "generation"])
                 .agg(alce_precision=("alce_precision", "mean"),
                      alce_recall=("alce_recall", "mean"),
                      grounded=("grounded", "mean"),
                      faithful_but_ungrounded=("faithful_but_ungrounded", "mean"),
                      n=("claim_id", "size"))
                 .round(3).reset_index())
    summary.to_csv(run_dir / "alce_summary.csv", index=False)

    print("\nALCE score against grounding\n")
    print(summary.to_string(index=False))
    print("\nRead the last round of each condition. Where alce_precision stays high and")
    print("grounded has fallen, the citations are faithful but ungrounded, and the")
    print("faithful_but_ungrounded column counts exactly those reports.")
    print(f"\nWritten to {run_dir / 'alce_summary.csv'}")


if __name__ == "__main__":
    main()
