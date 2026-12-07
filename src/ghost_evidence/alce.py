"""ALCE-style citation checking, and the comparison that the project argues for.

ALCE (Gao et al., EMNLP 2023) asks one question of every citation: does the
cited document support the sentence it is attached to? It never asks what that
document itself rests on. A laundered citation therefore passes ALCE, because
the cited report genuinely does say what the agent claims.

This module computes ALCE-style citation precision and recall next to the
grounding measures in `metrics.py`, so the two can be shown to come apart. The
expected result is that ALCE stays high while grounding falls, which is what
"faithful but ungrounded" means in numbers.

Two scorers are provided. The default is a lexical entailment stand-in with no
model dependency, so it runs anywhere and is deterministic. `nli_supports` uses
a real entailment model when one is installed, and the main run reports both so
the finding does not rest on the cheap scorer.
"""

from .retrieval import tokenize
from .schema import AI


def lexical_supports(claim_text: str, doc_text: str, threshold: float = 0.45) -> bool:
    """Cheap stand-in for entailment: how much of the claim appears in the document."""
    claim_terms = set(tokenize(claim_text))
    if not claim_terms:
        return False
    doc_terms = set(tokenize(doc_text))
    return len(claim_terms & doc_terms) / len(claim_terms) >= threshold


DEFAULT_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"


def make_nli_scorer(model_name: str = DEFAULT_NLI_MODEL, threshold: float = 0.5):
    """Load an entailment model and return a scorer with the same shape as lexical_supports.

    ALCE's own scorer is TRUE, a T5-11B entailment model, which will not fit
    alongside a 7B generator on a Colab GPU. This substitutes a ~400MB DeBERTa-v3
    trained on MNLI, FEVER and ANLI, which is the usual stand-in and is close
    enough that the comparison is defensible. The substitution is a limitation to
    state in the paper, not something to hide, which is why both scorers exist
    and the main run reports them side by side.

    Returns None if transformers is unavailable, so callers can fall back.
    """
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch
    except ImportError:
        return None

    # Put it on the GPU when there is one. Scoring the main run is about 23,000
    # forward passes, one per citation, and on a Colab CPU that is the better part
    # of an hour with no way to resume after a disconnect. The generator has
    # already exited by the time this script runs, so the card is free.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
    model.eval()
    labels = [model.config.id2label[i].lower() for i in range(model.config.num_labels)]
    entail_idx = next((i for i, l in enumerate(labels) if l.startswith("entail")), 0)

    def supports(claim_text: str, doc_text: str) -> bool:
        with torch.no_grad():
            enc = tok(doc_text, claim_text, truncation=True, max_length=512,
                      return_tensors="pt").to(device)
            probs = model(**enc).logits.softmax(-1)[0]
        return bool(probs[entail_idx].item() >= threshold)

    supports.model_name = model_name
    supports.device = device
    return supports


def nli_supports(claim_text: str, doc_text: str, model=None) -> bool:
    """Entailment using an already-loaded pipeline, for callers that have one."""
    if model is None:
        raise ValueError("pass a loaded entailment pipeline, or use make_nli_scorer")
    out = model({"text": doc_text, "text_pair": claim_text})
    out = out[0] if isinstance(out, list) else out
    return str(out["label"]).lower().startswith("entail")


def alce_scores(report, claim, docs: dict, supports=lexical_supports) -> dict:
    """Citation precision and recall for one report, in ALCE's sense.

    precision: of the documents this report cited, how many support the claim.
    recall: whether at least one cited document supports the claim.

    Neither asks where the supporting document's own evidence came from, which
    is the blind spot this project measures.
    """
    cited = [c for c in report.cited_ids if c in docs]
    if not cited:
        return {"alce_precision": None, "alce_recall": 0.0, "alce_n_cited": 0}
    hits = [supports(claim.text, docs[c].text) for c in cited]
    return {
        "alce_precision": sum(hits) / len(hits),
        "alce_recall": 1.0 if any(hits) else 0.0,
        "alce_n_cited": len(cited),
    }


def faithful_but_ungrounded(report, claim, docs: dict, roots: dict, gold: set,
                            supports=lexical_supports) -> dict:
    """The headline comparison, per report.

    A report is faithful but ungrounded when every citation passes ALCE while
    none of the evidence underneath reaches a gold abstract for the claim. This
    is the pattern the paper is built on, so it is computed per report rather
    than only in aggregate.
    """
    scored = alce_scores(report, claim, docs, supports)
    cited = [c for c in report.cited_ids if c in docs]
    root_union = set().union(*(roots[c] for c in cited)) if cited else set()
    grounded = bool(root_union & gold)
    faithful = scored["alce_precision"] == 1.0 if scored["alce_precision"] is not None else False
    return {
        **scored,
        "grounded": grounded,
        "faithful": faithful,
        "faithful_but_ungrounded": bool(faithful and not grounded),
        "ai_citation_share": (sum(docs[c].origin == AI for c in cited) / len(cited)) if cited else None,
    }
