"""What a document is, namely its id, text, whether it is human or AI, its round, and
what it cited.

Shared by every part of the pipeline.
"""

from dataclasses import asdict, dataclass, field
from typing import Optional

HUMAN = "human"    # original SciFact abstract
CANARY = "canary"  # planted fictional claim
AI = "ai"          # report written by a research agent

LABELS = ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")


@dataclass
class Document:
    id: str
    text: str
    origin: str
    title: str = ""
    generation: int = -1          # -1 for human and canary documents
    claim_id: Optional[int] = None
    verdict: Optional[str] = None
    cited_ids: list = field(default_factory=list)
    retrieved_ids: list = field(default_factory=list)
    condition: Optional[str] = None
    seed: Optional[int] = None
    parse_ok: bool = True
    n_invalid_citations: int = 0  # cited IDs that were not in the retrieved set

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Document":
        return cls(**d)


@dataclass
class Claim:
    id: int
    text: str
    label: str                    # SUPPORTS or REFUTES
    evidence_ids: list            # gold evidence abstract IDs (strings)


@dataclass
class Canary:
    doc_id: str
    token: str                    # unique fictional string, e.g. "ZQ-417"
    claim_id: int
    agrees: bool                  # True if the canary agrees with the gold label
