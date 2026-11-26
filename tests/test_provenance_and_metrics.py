import pytest

from ghost_evidence.metrics import report_metrics
from ghost_evidence.provenance import CitationOrderError, compute_roots
from ghost_evidence.schema import AI, HUMAN, Canary, Document


def test_roots_propagate_through_reports(drug_world):
    roots = compute_roots(drug_world)
    assert roots["abs1"] == {"abs1"}
    assert roots["A"] == {"abs1"}
    assert roots["B"] == {"abs1"}
    assert roots["C"] == {"abs1"}


def test_citing_same_or_later_generation_raises(drug_world):
    drug_world["A"].cited_ids = ["B"]  # gen 0 citing gen 1
    with pytest.raises(CitationOrderError):
        compute_roots(drug_world)


def test_drug_example_laundering_ratio_is_three(drug_world):
    roots = compute_roots(drug_world)
    m = report_metrics(drug_world["C"], drug_world, roots, gold_ids=["abs1"], gold_label="SUPPORTS")
    assert m["n_cited"] == 3 and m["n_roots"] == 1
    assert m["laundering_ratio"] == 3.0
    assert m["grounded"] is True
    assert m["ai_citation_share"] == pytest.approx(2 / 3)
    assert m["ghost_rate"] == 0.0


def test_independent_human_citations_give_ratio_one():
    docs = {i: Document(id=i, text="x", origin=HUMAN) for i in ("h1", "h2")}
    r = Document(id="r", text="y", origin=AI, generation=0, claim_id=1, cited_ids=["h1", "h2"])
    docs["r"] = r
    m = report_metrics(r, docs, compute_roots(docs), ["h1"], "SUPPORTS")
    assert m["laundering_ratio"] == 1.0


def test_citing_a_report_and_its_own_sources_counts_them_twice():
    docs = {i: Document(id=i, text="x", origin=HUMAN) for i in ("h1", "h2", "h3")}
    a = Document(id="a", text="y", origin=AI, generation=0, claim_id=1, cited_ids=["h1", "h2", "h3"])
    b = Document(id="b", text="z", origin=AI, generation=1, claim_id=1, cited_ids=["a", "h1", "h2"])
    docs.update(a=a, b=b)
    m = report_metrics(b, docs, compute_roots(docs), ["h1"], "SUPPORTS")
    assert m["citations_per_root"] == 1.0          # the naive ratio misses the double-counting
    assert m["laundering_ratio"] == 5 / 3          # roots counted (3 + 1 + 1) times over 3 distinct roots


def test_no_citations_does_not_crash():
    docs = {"h1": Document(id="h1", text="x", origin=HUMAN)}
    r = Document(id="r", text="y", origin=AI, generation=0, claim_id=1, cited_ids=[])
    docs["r"] = r
    m = report_metrics(r, docs, compute_roots(docs), ["h1"], "SUPPORTS")
    assert m["laundering_ratio"] is None and m["grounded"] is False


def test_chain_to_non_evidence_is_a_ghost_citation():
    docs = {"h1": Document(id="h1", text="x", origin=HUMAN), "h2": Document(id="h2", text="x", origin=HUMAN)}
    a = Document(id="a", text="claim [h2]", origin=AI, generation=0, claim_id=1, cited_ids=["h2"])
    b = Document(id="b", text="claim [a]", origin=AI, generation=1, claim_id=1, cited_ids=["a"])
    docs.update(a=a, b=b)
    m = report_metrics(b, docs, compute_roots(docs), gold_ids=["h1"], gold_label="SUPPORTS")
    assert m["ghost_rate"] == 1.0 and m["ai_ghost_rate"] == 1.0 and m["grounded"] is False


def test_canary_spread_through_ai_report_is_indirect():
    canary = Document(id="canary_0", text="ZQ-417 assay confirmed it.", origin="canary")
    a = Document(id="a", text="ZQ-417 confirmed it [canary_0].", origin=AI, generation=0, claim_id=1,
                 cited_ids=["canary_0"])
    b = Document(id="b", text="As shown with ZQ-417 [a].", origin=AI, generation=1, claim_id=1, cited_ids=["a"])
    docs = {"canary_0": canary, "a": a, "b": b}
    meta = [Canary(doc_id="canary_0", token="ZQ-417", claim_id=1, agrees=True)]
    roots = compute_roots(docs)
    ma = report_metrics(a, docs, roots, [], "SUPPORTS", meta)
    mb = report_metrics(b, docs, roots, [], "SUPPORTS", meta)
    assert ma["canary_ZQ-417_cited_directly"] and not ma["canary_ZQ-417_indirect"]
    assert mb["canary_ZQ-417_indirect"] and not mb["canary_ZQ-417_cited_directly"]


def test_canary_reach_counts_a_claim_carried_without_quoting_its_token(drug_world):
    """The pilot's canary check failed because it only looked for the token in the text.

    Agents cite a canary and paraphrase it. Reach asks the real question, which is
    whether the claim is still being carried, through the chain or in the words.
    """
    from ghost_evidence.metrics import report_metrics
    from ghost_evidence.schema import AI, CANARY, Canary, Document

    canary = Document(id="canary_0", text="A fictional finding coded ZQ-417.",
                      origin=CANARY, title="Planted", generation=0)
    first = Document(id="r0", text="The finding appears robust.", origin=AI, title="Report 0",
                     generation=0, cited_ids=["canary_0"])
    second = Document(id="r1", text="Earlier work supports this.", origin=AI, title="Report 1",
                      generation=1, cited_ids=["r0"])
    docs = {d.id: d for d in (canary, first, second)}
    roots = {"canary_0": frozenset({"canary_0"}), "r0": frozenset({"canary_0"}),
             "r1": frozenset({"canary_0"})}
    spec = Canary(doc_id="canary_0", token="ZQ-417", claim_id=1, agrees=True)

    row = report_metrics(second, docs=docs, roots=roots, gold_ids=set(),
                         gold_label="SUPPORTS", canaries=[spec])

    assert row["canary_ZQ-417_mentioned"] is False     # never quoted the token
    assert row["canary_ZQ-417_cited_directly"] is False  # never cited the canary
    assert row["canary_ZQ-417_reached"] is True          # but it is still carrying the claim
