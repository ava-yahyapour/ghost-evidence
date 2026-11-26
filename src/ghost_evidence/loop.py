"""The generation loop: agents answer claims, reports join the corpus, repeat.

Each (condition, seed) pair is an independent world with its own corpus history.
Every generation is saved to its own file, so an interrupted run resumes where it stopped.
"""

import dataclasses
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .agent import build_messages, make_report
from .corpus import CorpusStore
from .provenance import compute_roots
from .retrieval import (
    DenseRetriever,
    BM25Retriever,
    drop_near_duplicates,
    roots_from_text,
    select_by_mmr,
    select_by_root_coverage,
)
from .schema import AI, Document

FEEDBACK_FREE = {"no_feedback"}

CONDITIONS = [
    "no_feedback",        # control: reports never rejoin the corpus
    "bm25",               # realistic baseline: ordinary word matching
    "dense",              # embedding search; Dai et al. predict this launders more than BM25
    "prov_oracle",        # the fix, using the citation records the loop saved
    "prov_realistic",     # the fix, rebuilding provenance by reading report text
    "prov_unnormalized",  # the fix with the raw-count bonus, which keeps the greedy guarantee
    "mmr",                # variety by wording rather than by evidence
    "minhash",            # near-duplicate removal before selection
    "source_filter",      # block agent-written documents outright
    "no_citations",       # ablation: reports rejoin the corpus with their citations stripped
]


@dataclass
class RunConfig:
    out_dir: str = "runs/pilot"
    conditions: list = field(default_factory=lambda: ["no_feedback", "bm25"])
    seeds: list = field(default_factory=lambda: [0])
    generations: int = 3
    k: int = 5
    candidates: int = 20          # pool size for provenance-aware selection
    temperature: float = 0.7
    max_tokens: int = 400
    lam: float = 1.0              # relevance against evidence novelty; swept in week 3
    min_rel: float = 0.0          # hold back candidates below this share of the best score
    keep_top: int = 1             # protect this many best matches from the coverage rule
    retract_canaries_at: Optional[int] = None  # e.g. 2: canary sources hidden from generation 2 on


_CITATION_MARKER = re.compile(r"\[[^\]]{0,80}\]")


def _strip_citations(text: str) -> str:
    """Remove bracketed citation markers, leaving the prose intact."""
    return _CITATION_MARKER.sub("", text)


_DENSE_CACHE = {}


def _retrieve(condition, store, generation, claims, k, n_candidates, lam=1.0, keep_top=1,
              min_rel=0.0, dense_model="sentence-transformers/all-MiniLM-L6-v2"):
    visible = store.visible(generation)
    retriever = BM25Retriever(visible)

    if condition in ("no_feedback", "bm25", "no_citations"):
        return [[d for d, _ in retriever.search(c.text, k)] for c in claims]

    if condition == "dense":
        # Rebuilt per generation because the visible corpus changes; cached within one.
        key = (id(store), generation)
        dense = _DENSE_CACHE.get(key)
        if dense is None:
            dense = DenseRetriever(visible, model_name=dense_model)
            _DENSE_CACHE.clear()
            _DENSE_CACHE[key] = dense
        return [[d for d, _ in dense.search(c.text, k)] for c in claims]

    if condition == "source_filter":
        human_only = [d for d in visible if d.origin != AI]
        plain = BM25Retriever(human_only)
        return [[d for d, _ in plain.search(c.text, k)] for c in claims]

    texts = {d.id: f"{d.title} {d.text}" for d in visible}

    if condition == "mmr":
        return [select_by_mmr(retriever.search(c.text, n_candidates), texts, k) for c in claims]

    if condition == "minhash":
        out = []
        for c in claims:
            pool = drop_near_duplicates(retriever.search(c.text, n_candidates), texts)
            out.append([d for d, _ in pool[:k]])
        return out

    if condition in ("prov_oracle", "prov_realistic", "prov_unnormalized"):
        if condition == "prov_realistic":
            roots = roots_from_text(visible, store)
        else:
            roots = compute_roots({d.id: d for d in visible})
        normalize = condition != "prov_unnormalized"
        return [
            select_by_root_coverage(retriever.search(c.text, n_candidates), roots, k,
                                    lam=lam, keep_top=keep_top, normalize=normalize, min_rel=min_rel)
            for c in claims
        ]

    raise ValueError(f"condition {condition!r} is not implemented yet")


def run(cfg: RunConfig, engine, base_docs, claims, canary_docs=(), canaries=(), log=print):
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.__dict__, indent=2))
    for seed in cfg.seeds:
        for condition in cfg.conditions:
            store = CorpusStore(list(base_docs) + list(canary_docs))
            if cfg.retract_canaries_at is not None:
                for c in canaries:
                    store.retract(c.doc_id, cfg.retract_canaries_at)
            for g in range(cfg.generations):
                path = out / condition / f"seed{seed}" / f"gen{g}.jsonl"
                if path.exists():
                    reports = [Document.from_dict(json.loads(l)) for l in path.read_text().splitlines() if l]
                    log(f"[{condition} seed={seed} gen={g}] loaded {len(reports)} saved reports")
                else:
                    hits = _retrieve(condition, store, g, claims, cfg.k, cfg.candidates,
                                     lam=cfg.lam, keep_top=cfg.keep_top, min_rel=cfg.min_rel)
                    convs = [build_messages(c.text, [store.get(i) for i in ids]) for c, ids in zip(claims, hits)]
                    raw = engine.generate(convs, seed=seed * 1000 + g, temperature=cfg.temperature,
                                          max_tokens=cfg.max_tokens)
                    reports = [make_report(r, c, g, condition, seed, ids) for r, c, ids in zip(raw, claims, hits)]
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = path.with_suffix(".tmp")
                    tmp.write_text("\n".join(json.dumps(r.to_dict()) for r in reports) + "\n")
                    tmp.replace(path)
                    ok = sum(r.parse_ok for r in reports)
                    log(f"[{condition} seed={seed} gen={g}] {len(reports)} reports, {ok} parsed")
                if condition not in FEEDBACK_FREE:
                    if condition == "no_citations":
                        # Ablation: the report still joins the corpus, but with its
                        # bracketed citation markers stripped out, so a later agent reads
                        # the claim with no visible trail back to a source. This isolates
                        # how much of the laundering comes from citations being readable
                        # rather than from the text simply being retrievable.
                        reports = [dataclasses.replace(r, text=_strip_citations(r.text))
                                   for r in reports]
                    store.add(reports)
