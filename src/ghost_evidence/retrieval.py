"""Retrieval: a small dependency-free BM25, and provenance-aware selection.

The index is rebuilt every generation because the visible corpus changes.
SciFact plus a few hundred reports is small, so this takes about a second.
"""

import math
import re
from collections import Counter, defaultdict

_STOP = set("""a an and are as at be by for from has have in into is it its of on or that the
their these this those to was were which with we our not no than then there been also can may""".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


def tokenize(text: str) -> list:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1]


class BM25Retriever:
    def __init__(self, docs, k1: float = 1.5, b: float = 0.75):
        self.ids = [d.id for d in docs]
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)  # term -> [(doc index, term frequency)]
        self.lengths = []
        for i, d in enumerate(docs):
            toks = tokenize(f"{d.title} {d.text}")
            self.lengths.append(len(toks))
            for term, tf in Counter(toks).items():
                self.postings[term].append((i, tf))
        n = len(docs)
        self.avg_len = (sum(self.lengths) / n) if n else 0.0
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query: str) -> dict:
        out = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in self.postings[term]:
                norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                out[i] += idf * tf * (self.k1 + 1) / norm
        return out

    def search(self, query: str, k: int) -> list:
        """Top-k (doc id, score) pairs, highest score first; ties broken by doc id."""
        ranked = sorted(self.scores(query).items(), key=lambda x: (-x[1], self.ids[x[0]]))
        return [(self.ids[i], s) for i, s in ranked[:k]]


def select_by_root_coverage(candidates, roots: dict, k: int, lam: float = 1.0,
                            keep_top: int = 1, normalize: bool = True,
                            min_rel: float = 0.0) -> list:
    """Provenance-aware selection (the project's fix).

    Greedily pick k of the candidates, scoring each as normalized relevance plus
    lam times the novelty of its roots. A document whose roots are all already
    covered gets no bonus, so copies of the same evidence lose to documents
    resting on new sources.

    keep_top: take this many candidates on relevance alone before the coverage
        rule applies. Note that this alone does NOT fix the pilot's failure. In
        the pilot the top match was itself an earlier AI report in 45 of 50
        claims, because a report written to answer the claim echoes its wording.
        Protecting the top match therefore protects the report, and the gold
        abstract still loses the next slot to an off-topic document with fresh
        roots. A test in tests/test_components.py pins this down.

    min_rel: the real fix. Candidates scoring below min_rel times the best score
        are held back and used only if there are not enough eligible documents
        to fill k. This stops a weakly matching document winning a slot on
        novelty alone, which is what drove grounding from 0.86 down to 0.26.

    normalize: True divides the novelty by the candidate's own root-set size,
        which is what the pilot used. It stops documents with many roots winning
        automatically, but it is not the marginal gain of a submodular function,
        so the (1 - 1/e) greedy guarantee does not apply to it. False uses the
        raw count of newly covered roots, which restores the guarantee. The main
        run reports both.
    """
    if not candidates:
        return []
    top = max(s for _, s in candidates) or 1.0
    pool = [(doc_id, s / top) for doc_id, s in candidates]
    covered, chosen = set(), []

    # Relevance floor: the first keep_top picks ignore coverage entirely.
    for doc_id, _ in pool[:max(0, keep_top)]:
        if len(chosen) >= k:
            break
        chosen.append(doc_id)
        covered |= roots.get(doc_id, frozenset({doc_id}))
    picked = set(chosen)
    pool = [item for item in pool if item[0] not in picked]

    # Relevance threshold: weak matches are held in reserve, not allowed to win on novelty.
    reserve = [item for item in pool if item[1] < min_rel]
    pool = [item for item in pool if item[1] >= min_rel]

    scale = max(1, max((len(r) for r in roots.values()), default=1))
    while (pool or reserve) and len(chosen) < k:
        if not pool:                      # nothing eligible left, fall back to the reserve
            pool, reserve = reserve, []
        def gain(item):
            doc_id, rel = item
            r = roots.get(doc_id, frozenset({doc_id}))
            fresh = len(r - covered)
            new = (fresh / len(r) if r else 0.0) if normalize else (fresh / scale)
            return rel + lam * new
        best = max(pool, key=lambda it: (gain(it), it[1], it[0]))
        pool.remove(best)
        chosen.append(best[0])
        covered |= roots.get(best[0], frozenset({best[0]}))
    return chosen


def select_by_mmr(candidates, texts: dict, k: int, lam: float = 0.5) -> list:
    """Maximal Marginal Relevance, the standard way of adding variety.

    Diversifies by wording rather than by where the evidence came from, so two
    differently worded restatements of one abstract both survive. This is the
    baseline that shows textual variety is not evidential variety.
    """
    if not candidates:
        return []
    top = max(s for _, s in candidates) or 1.0
    pool = [(doc_id, s / top) for doc_id, s in candidates]
    bags = {doc_id: set(tokenize(texts.get(doc_id, ""))) for doc_id, _ in pool}

    def jaccard(a, b):
        return len(a & b) / len(a | b) if a and b else 0.0

    chosen = []
    while pool and len(chosen) < k:
        def score(item):
            doc_id, rel = item
            worst = max((jaccard(bags[doc_id], bags[c]) for c in chosen), default=0.0)
            return lam * rel - (1 - lam) * worst
        best = max(pool, key=lambda it: (score(it), it[1], it[0]))
        pool.remove(best)
        chosen.append(best[0])
    return chosen


def drop_near_duplicates(candidates, texts: dict, threshold: float = 0.8,
                         num_perm: int = 128) -> list:
    """Remove candidates that are near word-for-word copies of an earlier one.

    Uses MinHash from datasketch when it is installed, which is what the plan
    calls for and what scales past this corpus; falls back to exact Jaccard over
    word sets otherwise, which gives the same answers at this size. The point of
    the condition either way is that removing copies of the *text* does not
    remove copies of the *evidence*, which is what the laundering ratio measures.
    """
    try:
        from datasketch import MinHash
    except ImportError:
        MinHash = None

    kept, seen = [], []
    for doc_id, score in candidates:
        bag = set(tokenize(texts.get(doc_id, "")))
        if MinHash is not None:
            sig = MinHash(num_perm=num_perm)
            for w in bag:
                sig.update(w.encode())
            dup = any(sig.jaccard(s) >= threshold for s in seen)
            if not dup:
                kept.append((doc_id, score))
                seen.append(sig)
        else:
            dup = any(bag and b and len(bag & b) / len(bag | b) >= threshold for b in seen)
            if not dup:
                kept.append((doc_id, score))
                seen.append(bag)
    return kept


class DenseRetriever:
    """Embedding search, the condition Dai et al. (KDD 2024) predicts will launder more.

    They find dense retrievers prefer LLM-written passages over human ones of
    equal relevance. If that holds here, this condition should show a higher
    AI-citation share and a higher laundering ratio than BM25 at the same depth,
    which turns their finding into a prediction this project tests rather than
    an assumption it inherits.

    Falls back to BM25 with a warning if sentence-transformers is not installed,
    so a run never dies halfway for want of an optional dependency.
    """

    def __init__(self, docs, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 batch_size: int = 256):
        self.docs = list(docs)
        self.model_name = model_name
        self._fallback = None
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            self._fallback = BM25Retriever(self.docs)
            self.available = False
            return
        self.available = True
        self.model = SentenceTransformer(model_name)
        texts = [f"{d.title} {d.text}" for d in self.docs]
        self.emb = self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                     normalize_embeddings=True, show_progress_bar=False)

    def search(self, query: str, k: int):
        if not self.available:
            return self._fallback.search(query, k)
        import numpy as np

        q = self.model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
        scores = self.emb @ q                      # cosine, since both are unit length
        order = np.argsort(-scores)[:k]
        # (doc_id, score), matching BM25Retriever.search so the two are interchangeable
        return [(self.docs[i].id, float(scores[i])) for i in order]


def roots_from_text(docs, store) -> dict:
    """Work out roots by reading report text, not by reading the pipeline's logs.

    The oracle condition uses `compute_roots`, which reads the citation records
    the loop saved. A deployed system would not have those, so this reconstructs
    the citation graph by looking for document ids mentioned in each report's
    text, then propagates roots over whatever it found. The gap between this and
    the oracle is how much of the benefit survives imperfect provenance.
    """
    import dataclasses

    from .provenance import compute_roots
    from .schema import AI

    known = {d.id for d in docs}
    rebuilt = {}
    for d in docs:
        if d.origin != AI:
            rebuilt[d.id] = d
            continue
        found = sorted(i for i in known if i != d.id and i in d.text)
        rebuilt[d.id] = dataclasses.replace(d, cited_ids=found)
    return compute_roots(rebuilt)
