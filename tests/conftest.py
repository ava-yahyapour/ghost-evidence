import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ghost_evidence.schema import AI, HUMAN, Document  # noqa: E402

TOPICS = ["insulin resistance obesity", "vitamin d bone density", "statin cholesterol heart",
          "malaria parasite mosquito", "dopamine reward learning", "telomere length aging",
          "gut microbiome immunity", "aspirin platelet aggregation"]


@pytest.fixture
def scifact_dir(tmp_path):
    """A tiny dataset in the official SciFact file format."""
    d = tmp_path / "data"
    d.mkdir()
    corpus = []
    for i, topic in enumerate(TOPICS):
        for j in range(3):
            corpus.append({"doc_id": 1000 + 10 * i + j, "title": f"Study of {topic} {j}",
                           "abstract": [f"We studied {topic} in cohort {j}.",
                                        f"Results relate {topic} to outcome {j}.",
                                        "Further work is needed."], "structured": False})
    claims = []
    for i, topic in enumerate(TOPICS):
        label = "SUPPORT" if i % 2 == 0 else "CONTRADICT"
        claims.append({"id": i + 1, "claim": f"{topic.capitalize()} are linked.",
                       "evidence": {str(1000 + 10 * i): [{"sentences": [1], "label": label}]},
                       "cited_doc_ids": [1000 + 10 * i]})
    claims.append({"id": 99, "claim": "Mixed evidence claim.",
                   "evidence": {"1000": [{"sentences": [0], "label": "SUPPORT"}],
                                "1010": [{"sentences": [0], "label": "CONTRADICT"}]},
                   "cited_doc_ids": [1000, 1010]})
    claims.append({"id": 100, "claim": "No evidence claim.", "evidence": {}, "cited_doc_ids": [1001]})
    (d / "corpus.jsonl").write_text("\n".join(json.dumps(r) for r in corpus) + "\n")
    (d / "claims_train.jsonl").write_text("\n".join(json.dumps(r) for r in claims) + "\n")
    (d / "claims_dev.jsonl").write_text("")
    return d


@pytest.fixture
def drug_world():
    """The drug example: one abstract, cited by A; B cites abstract + A; C cites all three."""
    abstract = Document(id="abs1", text="Drug X may reduce inflammation.", origin=HUMAN)
    other = Document(id="abs2", text="Unrelated study.", origin=HUMAN)
    a = Document(id="A", text="Drug X reduces inflammation [abs1].", origin=AI, generation=0,
                 claim_id=1, cited_ids=["abs1"], verdict="SUPPORTS")
    b = Document(id="B", text="Drug X reduces inflammation [abs1, A].", origin=AI, generation=1,
                 claim_id=1, cited_ids=["abs1", "A"], verdict="SUPPORTS")
    c = Document(id="C", text="Drug X reduces inflammation [abs1, A, B].", origin=AI, generation=2,
                 claim_id=1, cited_ids=["abs1", "A", "B"], verdict="SUPPORTS")
    return {d.id: d for d in (abstract, other, a, b, c)}
