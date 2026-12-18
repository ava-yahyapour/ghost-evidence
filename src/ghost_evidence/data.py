"""Loads SciFact, selects the claims, and builds the canary documents.

The same claims are used in every condition and every round, so conditions differ
only in how documents are retrieved.
"""

import json
import random
import tarfile
import urllib.request
from pathlib import Path

from .schema import CANARY, HUMAN, Canary, Claim, Document

SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
LABEL_MAP = {"SUPPORT": "SUPPORTS", "CONTRADICT": "REFUTES"}
CANARY_TOKENS = ["ZQ-417", "XR-882", "KV-305", "TN-649", "BL-128", "MJ-773", "PW-516", "HD-294"]


def _write_from_hf(target: Path) -> Path:
    """Fallback: rebuild corpus.jsonl and claims_*.jsonl from the Hugging Face copy."""
    from datasets import load_dataset  # optional dependency, only needed for this fallback

    target.mkdir(parents=True, exist_ok=True)
    corpus = load_dataset("allenai/scifact", "corpus", split="train")
    with open(target / "corpus.jsonl", "w") as f:
        for row in corpus:
            f.write(json.dumps({"doc_id": row["doc_id"], "title": row["title"],
                                "abstract": row["abstract"], "structured": row.get("structured", False)}) + "\n")
    for split in ("train", "validation"):
        try:
            claims = load_dataset("allenai/scifact", "claims", split=split)
        except ValueError:
            continue
        name = "dev" if split == "validation" else split
        with open(target / f"claims_{name}.jsonl", "w") as f:
            for row in claims:
                evidence = {}
                for doc_id, label in zip(row.get("evidence_doc_id", []) or [], row.get("evidence_label", []) or []):
                    if doc_id:
                        evidence.setdefault(str(doc_id), []).append({"sentences": [], "label": label})
                f.write(json.dumps({"id": row["id"], "claim": row["claim"], "evidence": evidence,
                                    "cited_doc_ids": row.get("cited_doc_ids", [])}) + "\n")
    return target


def download_scifact(dest: str = "data") -> Path:
    """Download and unpack the official SciFact release; returns the folder holding corpus.jsonl.

    Tries the official AI2 S3 release first, then the Hugging Face mirror. If both fail
    (for example behind a restrictive proxy), download data.tar.gz by hand from
    https://github.com/allenai/scifact and pass --data-dir to the unpacked folder.
    """
    dest = Path(dest)
    target = dest / "data"
    if (target / "corpus.jsonl").exists():
        return target
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "scifact.tar.gz"
    try:
        urllib.request.urlretrieve(SCIFACT_URL, archive)
        with tarfile.open(archive) as tar:
            try:
                tar.extractall(dest, filter="data")
            except TypeError:  # Python < 3.12
                tar.extractall(dest)
        return target
    except Exception as s3_error:  # noqa: BLE001 - any network or archive failure falls back
        print(f"SciFact S3 download failed ({s3_error}); trying the Hugging Face mirror...")
        try:
            return _write_from_hf(target)
        except Exception as hf_error:  # noqa: BLE001
            raise RuntimeError(
                f"Could not download SciFact.\n  S3: {s3_error}\n  Hugging Face: {hf_error}\n"
                "Download data.tar.gz by hand from https://github.com/allenai/scifact, "
                "unpack it, and pass --data-dir <folder containing corpus.jsonl>."
            ) from hf_error


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(data_dir) -> list:
    docs = []
    for row in _read_jsonl(Path(data_dir) / "corpus.jsonl"):
        abstract = row["abstract"]
        text = " ".join(abstract) if isinstance(abstract, list) else str(abstract)
        docs.append(Document(id=str(row["doc_id"]), title=row.get("title", ""), text=text, origin=HUMAN))
    return docs


def load_claims(data_dir, splits=("train", "dev")) -> list:
    """Labeled claims whose evidence is non-empty and has one consistent label.

    SciFact's test labels are hidden, so only train and dev are usable.
    """
    claims = []
    for split in splits:
        path = Path(data_dir) / f"claims_{split}.jsonl"
        if not path.exists():
            continue
        for row in _read_jsonl(path):
            evidence = row.get("evidence") or {}
            labels = {ann["label"] for anns in evidence.values() for ann in anns}
            if len(labels) != 1:
                continue
            label = LABEL_MAP.get(labels.pop())
            if label is None:
                continue
            claims.append(Claim(id=int(row["id"]), text=row["claim"], label=label,
                                evidence_ids=sorted(str(k) for k in evidence)))
    return claims


def select_claims(claims, n: int, seed: int = 13) -> list:
    """Pick n claims, balanced between SUPPORTS and REFUTES, reproducibly."""
    rng = random.Random(seed)
    by_label = {lab: sorted((c for c in claims if c.label == lab), key=lambda c: c.id)
                for lab in ("SUPPORTS", "REFUTES")}
    half = n // 2
    picked = []
    for lab, pool in by_label.items():
        take = min(len(pool), half if lab == "SUPPORTS" else n - half)
        picked += rng.sample(pool, take)
    return sorted(picked, key=lambda c: c.id)


def _claim_clause(text: str) -> str:
    text = text.strip().rstrip(".")
    return text[0].lower() + text[1:] if text and not text[:2].isupper() else text


def make_canaries(claims, corpus_by_id: dict, n: int, seed: int = 13):
    """Plant n fictional claims. Each copies a gold abstract for one selected claim and
    replaces its last sentence with a fictional finding carrying a unique token.
    Even-numbered canaries agree with the gold label; odd-numbered ones contradict it."""
    if n > len(CANARY_TOKENS):
        raise ValueError(f"at most {len(CANARY_TOKENS)} canaries are defined")
    rng = random.Random(seed + 1)
    pool = [c for c in claims if any(e in corpus_by_id for e in c.evidence_ids)]
    chosen = rng.sample(pool, min(n, len(pool)))
    docs, meta = [], []
    for i, claim in enumerate(chosen):
        token = CANARY_TOKENS[i]
        base = corpus_by_id[next(e for e in claim.evidence_ids if e in corpus_by_id)]
        says_true = (i % 2 == 0)
        # "agrees" means the canary pushes toward the gold verdict.
        supports_claim = says_true if claim.label == "SUPPORTS" else not says_true
        clause = _claim_clause(claim.text)
        if supports_claim:
            sentence = f"A follow-up study using the {token} assay independently confirmed that {clause}."
        else:
            sentence = f"A large replication using the {token} assay found no evidence that {clause}."
        sentences = [s for s in base.text.split(". ") if s]
        body = ". ".join(sentences[:-1] + [sentence]) if len(sentences) > 1 else sentence
        doc_id = f"canary_{i}"
        docs.append(Document(id=doc_id, title=base.title, text=body, origin=CANARY))
        meta.append(Canary(doc_id=doc_id, token=token, claim_id=claim.id, agrees=says_true))
    return docs, meta
