"""Traces every document back to the original human papers underneath it.

A document's roots are the human or canary documents it ultimately rests on. A human
abstract is its own root; an AI report inherits the roots of everything it cites.
Reports may only cite earlier generations, so the graph is acyclic and roots can be
computed in one pass in creation order.
"""

from .schema import AI


class CitationOrderError(ValueError):
    """A report cites a report from the same or a later generation."""


def compute_roots(docs: dict) -> dict:
    roots = {}
    order = sorted(docs.values(), key=lambda d: (d.generation, d.id))
    for d in order:
        if d.origin != AI:
            roots[d.id] = frozenset({d.id})
            continue
        acc = set()
        for cid in d.cited_ids:
            cited = docs.get(cid)
            if cited is None:
                continue  # unknown ID: ignored here, counted as invalid elsewhere
            if cited.origin == AI and cited.generation >= d.generation:
                raise CitationOrderError(f"{d.id} (gen {d.generation}) cites {cid} (gen {cited.generation})")
            acc |= roots[cid]
        roots[d.id] = frozenset(acc)
    return roots
