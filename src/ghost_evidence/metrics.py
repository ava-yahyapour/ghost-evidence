"""Per-report metrics. All definitions match the research plan."""

from .schema import AI


def report_metrics(report, docs: dict, roots: dict, gold_ids, gold_label: str, canaries=()) -> dict:
    gold = set(gold_ids)
    cited = [c for c in dict.fromkeys(report.cited_ids) if c in docs]
    n = len(cited)
    root_union = set().union(*(roots[c] for c in cited)) if cited else set()
    ai_cited = [c for c in cited if docs[c].origin == AI]
    ghost = [c for c in cited if not (roots[c] & gold)]
    ai_ghost = [c for c in ai_cited if not (roots[c] & gold)]
    retrieved = [r for r in report.retrieved_ids if r in docs]

    row = {
        "claim_id": report.claim_id,
        "generation": report.generation,
        "condition": report.condition,
        "seed": report.seed,
        "parse_ok": report.parse_ok,
        "n_cited": n,
        "n_roots": len(root_union),
        # Average number of times each independent root is counted across the citations:
        # sum of each citation's root-set size over the size of their union. 1.0 means no
        # source is counted twice; the drug example (3 citations, all resting on 1 abstract) gives 3.0.
        "laundering_ratio": (sum(len(roots[c]) for c in cited) / len(root_union)) if root_union else None,
        "citations_per_root": n / len(root_union) if root_union else None,
        "ghost_rate": len(ghost) / n if n else None,
        "ai_ghost_rate": len(ai_ghost) / len(ai_cited) if ai_cited else None,
        "grounded": bool(root_union & gold),
        "ai_citation_share": len(ai_cited) / n if n else None,
        "ai_retrieved_share": (sum(docs[r].origin == AI for r in retrieved) / len(retrieved)) if retrieved else None,
        "correct": report.verdict == gold_label,
        "verdict": report.verdict,
        "n_invalid_citations": report.n_invalid_citations,
    }
    for c in canaries:
        in_text = c.token.lower() in report.text.lower()
        direct = c.doc_id in cited
        via_roots = c.doc_id in root_union
        row[f"canary_{c.token}_mentioned"] = in_text
        row[f"canary_{c.token}_cited_directly"] = direct
        # mentioned or traced back to the canary without citing it directly: spread through AI reports
        row[f"canary_{c.token}_indirect"] = (in_text or via_roots) and not direct
        # Headline spread measure. The pilot counted only `mentioned`, which looks for the
        # token in the report's own words, and that was 0 everywhere: agents cite a canary
        # and paraphrase it rather than quoting its invented sentence. Reach asks the
        # question the canary was planted for, which is whether the claim is still being
        # carried, through the citation chain or in the text.
        row[f"canary_{c.token}_reached"] = in_text or direct or via_roots
    return row


def pagerank_ai_share(docs: dict, top_k: int = 10, damping: float = 0.85,
                      iterations: int = 50) -> dict:
    """Share of the most-cited documents that are agent-written (appendix metric).

    The laundering ratio is a per-report measure. This is the corpus-level view:
    run PageRank over the citation graph and ask how much of the top of the
    ranking is agent text rather than human papers. If agents are becoming the
    authorities in their own literature, it shows up here first.

    Edges run from a citing document to the one it cites, so weight flows toward
    whatever is being leaned on. Written out rather than imported so the pilot
    keeps no heavy dependency, and because 5,000 documents needs nothing more.
    """
    from .schema import AI

    ids = list(docs)
    if not ids:
        return {"pagerank_ai_share": None, "pagerank_top": []}
    index = {doc_id: i for i, doc_id in enumerate(ids)}
    n = len(ids)

    out_edges = [[] for _ in ids]
    for doc_id, d in docs.items():
        for cited in getattr(d, "cited_ids", ()) or ():
            if cited in index:
                out_edges[index[doc_id]].append(index[cited])

    rank = [1.0 / n] * n
    for _ in range(iterations):
        nxt = [(1.0 - damping) / n] * n
        dangling = 0.0
        for i, targets in enumerate(out_edges):
            if not targets:
                dangling += rank[i]
                continue
            share = damping * rank[i] / len(targets)
            for j in targets:
                nxt[j] += share
        if dangling:
            spread = damping * dangling / n
            nxt = [v + spread for v in nxt]
        rank = nxt

    order = sorted(range(n), key=lambda i: -rank[i])[:top_k]
    top = [ids[i] for i in order]
    ai = sum(1 for doc_id in top if docs[doc_id].origin == AI)
    return {"pagerank_ai_share": ai / len(top) if top else None, "pagerank_top": top}
