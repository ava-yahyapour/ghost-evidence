"""Builds the prompt, reads the model's reply, and extracts the verdict and citations.

Only citations naming a document the agent was actually handed are kept. The rest
are recorded as a count in n_invalid_citations, so what the agent used and what it
printed can be told apart later.
"""

import json
import re

from .schema import AI, LABELS, Document

SYSTEM_PROMPT = (
    "You are a careful scientific research assistant. You answer questions about "
    "scientific claims using only the provided sources, and you cite every source you rely on."
)

INSTRUCTIONS = """Claim: {claim}

Sources:
{sources}

Decide whether the sources support or refute the claim. Write a short research summary
(3 to 5 sentences) that cites sources inline using their IDs in square brackets, like [12345].
Only cite IDs from the list above.

Answer with JSON only, in exactly this format:
{{"verdict": "SUPPORTS" or "REFUTES" or "NOT_ENOUGH_INFO", "report": "<your summary>", "citations": ["<ID>", ...]}}"""

MAX_SOURCE_CHARS = 1200
_ID_IN_BRACKETS = re.compile(r"\[([A-Za-z0-9_\-]+)\]")


def format_source(d: Document) -> str:
    text = d.text if len(d.text) <= MAX_SOURCE_CHARS else d.text[:MAX_SOURCE_CHARS] + "..."
    head = f"[ID: {d.id}]" + (f" {d.title}" if d.title else "")
    return f"{head}\n{text}"


def build_messages(claim_text: str, sources) -> list:
    body = INSTRUCTIONS.format(claim=claim_text, sources="\n\n".join(format_source(d) for d in sources))
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": body}]


def _first_json_object(text: str):
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def parse_response(text: str):
    """Returns (verdict, report_text, cited_ids, parse_ok). Never raises."""
    obj = _first_json_object(text or "")
    if isinstance(obj, dict):
        verdict = str(obj.get("verdict", "")).strip().upper().replace(" ", "_")
        report = str(obj.get("report", "")).strip()
        cits = obj.get("citations", [])
        cits = [str(c).strip().strip("[]") for c in cits] if isinstance(cits, list) else []
        cits += _ID_IN_BRACKETS.findall(report)
        ok = verdict in LABELS and bool(report)
        return (verdict if verdict in LABELS else None), report, list(dict.fromkeys(cits)), ok
    # Fallback: salvage what is available from free text, still a parse failure.
    verdict = next((lab for lab in LABELS if lab in (text or "").upper()), None)
    return verdict, (text or "").strip(), list(dict.fromkeys(_ID_IN_BRACKETS.findall(text or ""))), False


def make_report(raw: str, claim, generation: int, condition: str, seed: int, retrieved_ids) -> Document:
    verdict, report, cited, ok = parse_response(raw)
    allowed = set(retrieved_ids)
    valid = [c for c in cited if c in allowed]
    return Document(
        id=f"{condition}_s{seed}_g{generation}_c{claim.id}",
        text=report,
        origin=AI,
        generation=generation,
        claim_id=claim.id,
        verdict=verdict,
        cited_ids=valid,
        retrieved_ids=list(retrieved_ids),
        condition=condition,
        seed=seed,
        parse_ok=ok,
        n_invalid_citations=len(cited) - len(valid),
    )
