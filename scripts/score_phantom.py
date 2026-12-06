"""Count the citations an agent made to papers it was never shown, and recount
grounding and laundering the way a reader of the report would count them.

Why this script exists. agent.py keeps only the citations whose ID was in the
set of documents the agent was actually handed, and records the rest as a count
in n_invalid_citations. That is a defensible way to measure what evidence an
agent really used. It is the wrong way to measure what this project is about,
which is how well supported a claim looks to somebody reading the report. A
reader who sees [39984099] believes the agent read that paper.

So every number here is reported twice.

    strict      only citations to documents the agent was handed (what the
                pipeline already does)
    as read     every citation the report makes, including the ones pointing at
                documents the agent never saw

Two limits worth knowing. The count in n_invalid_citations is exact, because the
pipeline saved it. The identities of those citations were not saved, so this
script recovers them by re-reading each report's text for bracketed IDs. The
agent can also return citations in a JSON field that was never written to disk,
so recovery can miss some. The script prints how much of n_invalid_citations it
managed to recover, and the "as read" numbers are therefore a floor.

    python scripts/score_phantom.py --run-dir runs/main
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ghost_evidence.agent import _ID_IN_BRACKETS  # noqa: E402
from ghost_evidence.analyze import load_reports  # noqa: E402
from ghost_evidence.data import (download_scifact, load_claims, load_corpus,  # noqa: E402
                                 make_canaries, select_claims)
from ghost_evidence.provenance import compute_roots  # noqa: E402


def phantom_ids(report, docs: dict) -> list:
    """IDs the report cites in its text that were never handed to it.

    Restricted to IDs that name a real document, so a mangled number in the
    model's prose is not counted as a citation.
    """
    seen = set(report.retrieved_ids)
    out = []
    for i in dict.fromkeys(_ID_IN_BRACKETS.findall(report.text or "")):
        if i in docs and i not in seen and i != report.id:
            out.append(i)
    return out


def table(run_dir, base_docs, claims, canary_docs=()) -> pd.DataFrame:
    claim_by_id = {c.id: c for c in claims}
    base = {d.id: d for d in list(base_docs) + list(canary_docs)}
    rows = []
    for (condition, seed), reports in load_reports(run_dir).items():
        docs = dict(base)
        docs.update({r.id: r for r in reports})
        roots = compute_roots(docs)
        for r in reports:
            gold = set(claim_by_id[r.claim_id].evidence_ids)
            strict = [c for c in dict.fromkeys(r.cited_ids) if c in docs]
            ghosts = phantom_ids(r, docs)
            as_read = list(dict.fromkeys(strict + ghosts))

            def counted(ids):
                """Roots, laundering ratio and grounding for a set of citations.

                The ratio is undefined when the citations rest on no roots at
                all, which is not a corner case here. A report whose citations
                were all rejected gets an empty root set, so a later report that
                cites only such reports is citing documents that rest on
                nothing. metrics.py returns None in that situation and this
                matches it, rather than dividing by zero.
                """
                if not ids:
                    return 0, None, False
                union = set().union(*(roots[i] for i in ids))
                if not union:
                    return 0, None, False
                ratio = sum(len(roots[i]) for i in ids) / len(union)
                return len(union), ratio, bool(union & gold)

            _, strict_ratio, strict_grounded = counted(strict)
            _, read_ratio, read_grounded = counted(as_read)
            rows.append({
                "condition": condition, "seed": seed, "generation": r.generation,
                "claim_id": r.claim_id,
                "n_cited": len(strict),
                # Citations to a document that rests on nothing at all. An AI report
                # whose own citations were all rejected has an empty root set, so
                # citing it is citing a document with no evidence under it anywhere.
                "n_rootless": sum(1 for i in strict if not roots[i]),
                "n_invalid": r.n_invalid_citations,     # exact, from the run
                "n_phantom_found": len(ghosts),         # recovered from the text
                # A phantom citation that points at the gold paper is the sharpest
                # case: the right evidence, named correctly, by an agent that never
                # read it.
                "phantom_hits_gold": bool(set().union(*(roots[i] for i in ghosts)) & gold) if ghosts else False,
                "laundering_strict": strict_ratio,
                "laundering_as_read": read_ratio,
                "grounded_strict": strict_grounded,
                "grounded_as_read": read_grounded,
            })
    return pd.DataFrame(rows)


def rootless_supply(run_dir, base_docs, canary_docs=()) -> pd.DataFrame:
    """How many reports in each condition's own corpus rest on nothing at all.

    A report whose citations were all rejected has an empty root set, so citing
    it is citing a document with no evidence under it anywhere. The December
    report claimed the provenance selector prefers such documents. That is
    wrong: it scores an empty root set as zero novelty and picks them last.

    The remaining explanation is supply rather than preference. A condition with
    more unread citations produces more reports whose citations are all
    rejected, and those reports then circulate in its own corpus. This counts
    them, so the explanation can be checked instead of asserted.
    """
    base = {d.id: d for d in list(base_docs) + list(canary_docs)}
    rows = []
    for (condition, seed), reports in load_reports(run_dir).items():
        docs = dict(base)
        docs.update({r.id: r for r in reports})
        roots = compute_roots(docs)
        for r in reports:
            rows.append({"condition": condition, "seed": seed, "generation": r.generation,
                         "rootless": not roots[r.id]})
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    return (d.groupby(["condition", "generation"])["rootless"]
             .agg(reports="size", rootless_reports="sum", share="mean")
             .reset_index())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="runs/main")
    p.add_argument("--data-dir", default=None,
                   help="folder holding corpus.jsonl; found or downloaded when omitted")
    p.add_argument("--n-claims", type=int, default=150)
    p.add_argument("--n-canaries", type=int, default=8)
    a = p.parse_args()

    # SciFact unpacks into <dest>/data, so a bare 'data' is the wrong folder.
    data_dir = Path(a.data_dir) if a.data_dir else download_scifact("data")
    corpus = load_corpus(data_dir)
    claims = select_claims(load_claims(data_dir), a.n_claims)
    canary_docs, _ = make_canaries(claims, {d.id: d for d in corpus}, a.n_canaries)

    df = table(a.run_dir, corpus, claims, canary_docs)
    if df.empty:
        raise SystemExit(f"no reports found under {a.run_dir}")
    out = Path(a.run_dir) / "phantom_per_report.csv"
    df.to_csv(out, index=False)

    g = df.groupby(["condition", "generation"])
    s = pd.DataFrame({
        "n_reports": g.size(),
        "cites_per_report": g["n_cited"].mean(),
        "phantom_per_report": g["n_invalid"].mean(),
        "phantom_share": g.apply(
            lambda x: x["n_invalid"].sum() / max(1, x["n_invalid"].sum() + x["n_cited"].sum()),
            include_groups=False),
        "reports_with_a_phantom": g.apply(lambda x: (x["n_invalid"] > 0).mean(), include_groups=False),
        "phantom_hits_gold": g["phantom_hits_gold"].mean(),
        "rootless_per_report": g["n_rootless"].mean(),
        "laundering_strict": g["laundering_strict"].mean(),
        "laundering_as_read": g["laundering_as_read"].mean(),
        "grounded_strict": g["grounded_strict"].mean(),
        "grounded_as_read": g["grounded_as_read"].mean(),
    }).reset_index()
    s.to_csv(Path(a.run_dir) / "phantom_summary.csv", index=False)

    supply = rootless_supply(a.run_dir, corpus, canary_docs)
    if not supply.empty:
        supply.to_csv(Path(a.run_dir) / "rootless_supply.csv", index=False)
        print("\nReports that rest on nothing at all, by condition and round")
        print("(the supply side: are they preferred, or just more numerous?)")
        print(supply.round(3).to_string(index=False))

    recovered = df["n_phantom_found"].sum()
    claimed = df["n_invalid"].sum()
    print(s.round(3).to_string(index=False))
    print(f"\nRecovered {recovered} of {claimed} rejected citations from the report text "
          f"({recovered / claimed:.0%})." if claimed else "\nNo rejected citations in this run.")
    print("Counts in phantom_per_report and phantom_share are exact. The as-read")
    print("columns use only the recovered ones, so they are a floor.")
    print(f"\nWritten to {out} and phantom_summary.csv")


if __name__ == "__main__":
    main()
