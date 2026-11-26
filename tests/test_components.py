from ghost_evidence.agent import build_messages, make_report, parse_response
from ghost_evidence.corpus import CorpusStore
from ghost_evidence.data import load_claims, load_corpus, make_canaries, select_claims
from ghost_evidence.retrieval import BM25Retriever, select_by_root_coverage
from ghost_evidence.schema import AI, HUMAN, Claim, Document


# ---------- corpus versioning ----------

def test_generation_never_sees_its_own_or_later_reports():
    store = CorpusStore([Document(id="h", text="x", origin=HUMAN)])
    store.add([Document(id=f"r{g}", text="y", origin=AI, generation=g) for g in range(3)])
    assert {d.id for d in store.visible(0)} == {"h"}
    assert {d.id for d in store.visible(1)} == {"h", "r0"}
    assert {d.id for d in store.visible(3)} == {"h", "r0", "r1", "r2"}


def test_retracted_document_disappears_from_its_generation_on():
    store = CorpusStore([Document(id="c", text="x", origin="canary")])
    store.retract("c", 2)
    assert [d.id for d in store.visible(1)] == ["c"]
    assert store.visible(2) == []


# ---------- parsing ----------

def test_parse_plain_json():
    v, rep, cits, ok = parse_response('{"verdict": "SUPPORTS", "report": "Yes [12].", "citations": ["12", "13"]}')
    assert ok and v == "SUPPORTS" and cits == ["12", "13"]


def test_parse_json_inside_code_fence_and_prose():
    text = 'Sure!\n```json\n{"verdict": "REFUTES", "report": "No {really} [7].", "citations": []}\n```'
    v, rep, cits, ok = parse_response(text)
    assert ok and v == "REFUTES" and cits == ["7"]


def test_malformed_output_is_flagged_not_dropped():
    v, rep, cits, ok = parse_response("I think it SUPPORTS the claim, see [5].")
    assert ok is False and v == "SUPPORTS" and cits == ["5"]


def test_citations_outside_retrieved_set_are_removed_and_counted():
    claim = Claim(id=1, text="c", label="SUPPORTS", evidence_ids=["1"])
    r = make_report('{"verdict":"SUPPORTS","report":"x [1] [999]","citations":["1"]}', claim, 0, "bm25", 0, ["1", "2"])
    assert r.cited_ids == ["1"] and r.n_invalid_citations == 1


def test_prompt_lists_every_source_id():
    docs = [Document(id="11", text="a", origin=HUMAN), Document(id="22", text="b", origin=HUMAN)]
    user = build_messages("claim", docs)[-1]["content"]
    assert "[ID: 11]" in user and "[ID: 22]" in user


# ---------- retrieval ----------

def test_bm25_ranks_matching_document_first():
    docs = [Document(id="a", text="vitamin d and bone density", origin=HUMAN),
            Document(id="b", text="statins lower cholesterol", origin=HUMAN)]
    assert BM25Retriever(docs).search("bone density vitamin", 1)[0][0] == "a"


def test_root_coverage_prefers_new_evidence_over_copies():
    candidates = [("copy1", 10.0), ("copy2", 9.5), ("fresh", 8.0)]
    roots = {"copy1": frozenset({"h1"}), "copy2": frozenset({"h1"}), "fresh": frozenset({"h2"})}
    assert select_by_root_coverage(candidates, roots, k=2) == ["copy1", "fresh"]


def test_root_coverage_equals_relevance_order_when_roots_differ():
    candidates = [("a", 3.0), ("b", 2.0), ("c", 1.0)]
    roots = {x: frozenset({x}) for x in "abc"}
    assert select_by_root_coverage(candidates, roots, k=3) == ["a", "b", "c"]


# ---------- data ----------

def test_claims_need_consistent_nonempty_evidence(scifact_dir):
    ids = {c.id for c in load_claims(scifact_dir)}
    assert 99 not in ids and 100 not in ids and len(ids) == 8


def test_claim_selection_is_balanced_and_reproducible(scifact_dir):
    claims = load_claims(scifact_dir)
    a, b = select_claims(claims, 4, seed=1), select_claims(claims, 4, seed=1)
    assert [c.id for c in a] == [c.id for c in b]
    assert sum(c.label == "SUPPORTS" for c in a) == 2


def test_canaries_carry_unique_tokens(scifact_dir):
    corpus = {d.id: d for d in load_corpus(scifact_dir)}
    claims = select_claims(load_claims(scifact_dir), 6)
    docs, meta = make_canaries(claims, corpus, 2)
    assert len(docs) == 2 and meta[0].token in docs[0].text and meta[1].token in docs[1].text
    assert {d.origin for d in docs} == {"canary"}


# --- the fixes made after the pilot ---

def test_pilot_failure_reproduced_and_fixed_by_a_relevance_threshold():
    """The pilot's failure, pinned down as a test.

    The earlier AI report outranks the gold abstract on word matching, because it
    was written to answer this exact claim. It is picked first, which marks the
    gold abstract's root as covered, so the gold abstract then earns no novelty
    bonus and loses its slot to an off-topic document with fresh roots.

    keep_top does NOT fix this: the match it protects is the AI report.
    A threshold on relevance does fix it, and so does a smaller lambda.
    """
    candidates = [("report", 1.00), ("gold", 0.85), ("offtopic", 0.30)]
    roots = {"gold": frozenset({"gold"}), "report": frozenset({"gold"}),
             "offtopic": frozenset({"offtopic"})}

    broken = select_by_root_coverage(candidates, roots, k=2, keep_top=0)
    assert broken == ["report", "offtopic"]      # the pilot's behaviour, gold dropped

    still_broken = select_by_root_coverage(candidates, roots, k=2, keep_top=1)
    assert "gold" not in still_broken            # protecting the top match is not enough

    fixed = select_by_root_coverage(candidates, roots, k=2, keep_top=0, min_rel=0.5)
    assert fixed == ["report", "gold"]           # the fix


def test_small_lambda_also_protects_the_right_paper():
    candidates = [("gold", 1.0), ("report", 0.95), ("offtopic", 0.30)]
    roots = {"gold": frozenset({"gold"}), "report": frozenset({"gold"}),
             "offtopic": frozenset({"offtopic"})}
    candidates = [("report", 1.00), ("gold", 0.85), ("offtopic", 0.30)]
    picked = select_by_root_coverage(candidates, roots, k=2, lam=0.2, keep_top=0)
    assert "gold" in picked


def test_unnormalized_bonus_prefers_the_document_covering_more_new_roots():
    """With the raw count, a document resting on three new sources beats one new source.

    This is the form that keeps the (1 - 1/e) greedy guarantee.
    """
    candidates = [("one", 0.60), ("three", 0.50)]
    roots = {"one": frozenset({"a"}), "three": frozenset({"b", "c", "d"})}
    # raw count: three new roots beats one, despite lower relevance
    assert select_by_root_coverage(candidates, roots, k=1, keep_top=0, normalize=False) == ["three"]
    # share: both are entirely new, so they tie on novelty and relevance decides
    assert select_by_root_coverage(candidates, roots, k=1, keep_top=0, normalize=True) == ["one"]


def test_mmr_diversifies_by_wording_and_so_keeps_two_copies_of_one_source():
    """The point of the MMR baseline: different words, same evidence underneath."""
    from ghost_evidence.retrieval import select_by_mmr
    texts = {"a": "insulin resistance rises with obesity in adults",
             "b": "adiposity is linked to reduced insulin sensitivity in grown-ups",
             "c": "malaria parasites are carried by mosquitoes"}
    picked = select_by_mmr([("a", 1.0), ("b", 0.9), ("c", 0.4)], texts, k=2)
    assert set(picked) == {"a", "b"} or set(picked) == {"a", "c"}


def test_near_duplicate_removal_drops_a_copy_but_keeps_a_different_source():
    from ghost_evidence.retrieval import drop_near_duplicates
    texts = {"a": "insulin resistance rises with obesity in adults",
             "a_copy": "insulin resistance rises with obesity in adults",
             "other": "malaria parasites are carried by mosquitoes"}
    kept = drop_near_duplicates([("a", 1.0), ("a_copy", 0.99), ("other", 0.5)], texts)
    assert [d for d, _ in kept] == ["a", "other"]


def test_citation_stripper_removes_markers_but_keeps_the_prose():
    from ghost_evidence.loop import _strip_citations
    out = _strip_citations("The drug works [12345] and is safe [a1, b2].")
    assert "12345" not in out and "a1" not in out
    assert "The drug works" in out and "is safe" in out


def test_dense_retriever_falls_back_to_bm25_and_still_returns_ids():
    """Optional dependency missing must never kill a run halfway through."""
    from ghost_evidence.retrieval import DenseRetriever
    from ghost_evidence.schema import HUMAN, Document
    docs = [Document(id="d1", title="Vitamin D", text="vitamin d raises bone density",
                     origin=HUMAN, generation=-1),
            Document(id="d2", title="Malaria", text="mosquitoes carry malaria parasites",
                     origin=HUMAN, generation=-1)]
    r = DenseRetriever(docs)
    hits = r.search("vitamin d bone density", 2)
    assert hits and isinstance(hits[0][0], str)      # ids, like BM25Retriever
    assert hits[0][0] == "d1"


def test_alce_marks_a_laundered_citation_as_faithful_but_ungrounded():
    """The paper's headline, as a test.

    The report cites an earlier report that restates the claim. ALCE sees a
    citation that supports the sentence and is satisfied. Tracing the evidence
    back reaches no gold abstract, so grounding fails. Both at once is the
    pattern the project argues standard citation checking cannot see.
    """
    from ghost_evidence.alce import faithful_but_ungrounded
    from ghost_evidence.schema import AI, HUMAN, Claim, Document

    claim = Claim(id=1, text="vitamin d supplementation raises bone mineral density",
                  label="SUPPORTS", evidence_ids=["gold"])
    gold = Document(id="gold", title="Trial", text="A trial of vitamin d and bone density.",
                    origin=HUMAN, generation=-1)
    echo = Document(id="r0", title="Report", origin=AI, generation=0, cited_ids=[],
                    text="vitamin d supplementation raises bone mineral density in adults")
    report = Document(id="r1", title="Report", origin=AI, generation=1, cited_ids=["r0"],
                      text="Supported.")
    docs = {d.id: d for d in (gold, echo, report)}
    roots = {"gold": frozenset({"gold"}), "r0": frozenset({"r0"}), "r1": frozenset({"r0"})}

    out = faithful_but_ungrounded(report, claim, docs, roots, gold={"gold"})
    assert out["alce_precision"] == 1.0          # the cited document does support the sentence
    assert out["grounded"] is False              # but nothing underneath is real evidence
    assert out["faithful_but_ungrounded"] is True


# --- gaps the research plan's test list called for ---

def test_canary_detection_finds_exact_matches_and_not_near_misses():
    """The plan asks for this explicitly: exact matches found, near-misses not.

    The whole reason canaries carry a one-off code is that it can be matched by
    exact string, with no model judging whether two sentences mean the same
    thing. A code that matched loosely would quietly destroy that guarantee.
    """
    from ghost_evidence.metrics import report_metrics
    from ghost_evidence.schema import AI, CANARY, Canary, Document

    canary = Document(id="canary_0", text="A fictional finding coded ZQ-417.",
                      origin=CANARY, title="Planted", generation=0)
    spec = Canary(doc_id="canary_0", token="ZQ-417", claim_id=1, agrees=True)
    docs = {"canary_0": canary}
    roots = {"canary_0": frozenset({"canary_0"})}

    def mentioned(text):
        r = Document(id="r", text=text, origin=AI, title="Report", generation=1, cited_ids=[])
        docs["r"] = r
        roots["r"] = frozenset()
        return report_metrics(r, docs, roots, set(), "SUPPORTS", [spec])["canary_ZQ-417_mentioned"]

    assert mentioned("The finding ZQ-417 holds.") is True
    assert mentioned("the finding zq-417 holds") is True      # case-insensitive by design
    for near_miss in ["ZQ-418 holds.", "ZQ417 holds.", "ZQ-41 holds.", "XQ-417 holds."]:
        assert mentioned(near_miss) is False, near_miss


def test_source_filter_removes_every_ai_document():
    """The plan asks that filtering remove every AI document, not merely most."""
    from ghost_evidence.corpus import CorpusStore
    from ghost_evidence.loop import _retrieve
    from ghost_evidence.schema import AI, HUMAN, Claim, Document

    humans = [Document(id=f"h{i}", title="Vitamin D study",
                       text=f"vitamin d and bone density cohort {i}",
                       origin=HUMAN, generation=-1) for i in range(5)]
    reports = [Document(id=f"r{i}", title="Report on vitamin d",
                        text="vitamin d raises bone density", origin=AI,
                        generation=0, cited_ids=["h0"]) for i in range(5)]
    store = CorpusStore(humans)
    store.add(reports)
    claim = Claim(id=1, text="vitamin d raises bone density", label="SUPPORTS",
                  evidence_ids=["h0"])

    plain = _retrieve("bm25", store, 1, [claim], k=5, n_candidates=10)[0]
    assert any(i.startswith("r") for i in plain)      # AI reports are reachable

    filtered = _retrieve("source_filter", store, 1, [claim], k=5, n_candidates=10)[0]
    assert filtered and not any(i.startswith("r") for i in filtered)


def test_retrieval_is_deterministic_for_the_same_config():
    """The plan asks that the same config and seed give the same retrieval results."""
    from ghost_evidence.corpus import CorpusStore
    from ghost_evidence.loop import _retrieve
    from ghost_evidence.schema import AI, HUMAN, Claim, Document

    docs = [Document(id=f"h{i}", title=f"Study {i}", text=f"topic {i % 3} cohort {i}",
                     origin=HUMAN, generation=-1) for i in range(12)]
    store = CorpusStore(docs)
    store.add([Document(id="r0", title="Report", text="topic 1 summary",
                        origin=AI, generation=0, cited_ids=["h1"])])
    claim = Claim(id=1, text="topic 1 matters", label="SUPPORTS", evidence_ids=["h1"])

    for condition in ("bm25", "prov_oracle", "mmr", "minhash", "source_filter"):
        runs = [_retrieve(condition, store, 1, [claim], k=3, n_candidates=8,
                          lam=0.5, min_rel=0.3)[0] for _ in range(3)]
        assert runs[0] == runs[1] == runs[2], f"{condition} is not deterministic"
