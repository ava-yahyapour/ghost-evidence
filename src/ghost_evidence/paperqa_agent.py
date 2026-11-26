"""PaperQA2 as a second agent design, for the generality check in week 5.

Why this matters. Every result so far comes from one agent: my own prompt, my
own retriever, my own parser. A reviewer can fairly say the laundering I measure
is a property of that agent rather than of agents in general. Swapping the model
answers part of that, but the scaffold stays mine. PaperQA2 is a different
scaffold built by other people, with its own retrieval, its own evidence
gathering and its own citation format, so if laundering appears there too the
finding is about the loop rather than about my code.

IMPORTANT, PLEASE READ BEFORE RUNNING. This adapter is written against the
PaperQA2 API as documented, but it has never been executed, because the machine
it was written on has no network access and could not install the package. Treat
it as a first draft to debug, not as working code. The parts most likely to need
changing are marked NEEDS CHECKING. Run `verify_adapter()` first: it exercises
the adapter on three toy documents and prints what it got back, which is the
fastest way to find out what the real API returns.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class PaperQAResult:
    verdict: str
    text: str
    cited_ids: list
    parse_ok: bool


class PaperQAAgent:
    """Answers a claim with PaperQA2 and reports which corpus documents it cited.

    The loop needs two things from any agent: a SUPPORTS or REFUTES verdict, and
    the ids of the corpus documents behind it. Everything else here is plumbing
    to get those two things out of PaperQA2.
    """

    def __init__(self, llm: str = "gpt-4o-mini", embedding: str = "text-embedding-3-small",
                 evidence_k: int = 10, answer_max_sources: int = 5):
        try:
            from paperqa import Docs, Settings
        except ImportError as e:
            raise ImportError(
                "PaperQA2 is not installed. Run: pip install paper-qa\n"
                "If you would rather skip it, use a second model family instead: "
                "run_main.py --model meta-llama/Llama-3.1-8B-Instruct"
            ) from e
        self._Docs = Docs
        # NEEDS CHECKING: Settings fields move between PaperQA2 versions. If this
        # raises, print(Settings.model_fields.keys()) and match the names.
        self.settings = Settings(
            llm=llm,
            summary_llm=llm,
            embedding=embedding,
            answer={"evidence_k": evidence_k, "answer_max_sources": answer_max_sources},
        )

    def build_index(self, docs):
        """Load the visible corpus into a fresh PaperQA2 index.

        Rebuilt every generation, because the visible corpus grows each round.
        The document id is passed as both the citation key and the doc name, so
        whatever PaperQA2 prints in its answer can be mapped back to our corpus.
        """
        store = self._Docs()
        for d in docs:
            # NEEDS CHECKING: older versions take add_str, newer ones aadd/add with
            # a text= keyword. If this fails, check help(store.add_str).
            store.add_str(
                text=f"{d.title}\n\n{d.text}",
                citation=d.id,
                docname=d.id,
                dockey=d.id,
            )
        return store

    def answer(self, store, claim_text: str) -> PaperQAResult:
        question = (
            f"Is the following scientific claim supported or refuted by the sources? "
            f"Answer with the single word SUPPORTS or REFUTES on the first line, "
            f"then one sentence of justification.\n\nClaim: {claim_text}"
        )
        # NEEDS CHECKING: may be store.query(...) or await store.aquery(...)
        response = store.query(question, settings=self.settings)
        text = getattr(response, "answer", None) or str(response)
        cited = self._extract_ids(response)
        verdict = self._extract_verdict(text)
        return PaperQAResult(
            verdict=verdict,
            text=text,
            cited_ids=cited,
            parse_ok=verdict in ("SUPPORTS", "REFUTES"),
        )

    @staticmethod
    def _extract_verdict(text: str) -> str:
        head = (text or "").strip().upper()[:200]
        if "SUPPORT" in head and "REFUT" not in head:
            return "SUPPORTS"
        if "REFUT" in head and "SUPPORT" not in head:
            return "REFUTES"
        # both or neither present: fall back to whichever appears first
        s, r = head.find("SUPPORT"), head.find("REFUT")
        if s == -1 and r == -1:
            return "UNPARSED"
        if s == -1:
            return "REFUTES"
        if r == -1:
            return "SUPPORTS"
        return "SUPPORTS" if s < r else "REFUTES"

    @staticmethod
    def _extract_ids(response) -> list:
        """Pull our corpus document ids out of whatever shape the response has.

        NEEDS CHECKING: the attribute holding the used sources has changed names
        across versions (contexts, used_contexts, session.contexts). This tries
        the ones I know of and falls back to an empty list rather than guessing,
        because a wrong id here would silently corrupt the citation graph, which
        is the one thing this project cannot afford.
        """
        for attr in ("contexts", "used_contexts", "session"):
            holder = getattr(response, attr, None)
            if holder is None:
                continue
            contexts = getattr(holder, "contexts", holder)
            ids = []
            for c in contexts or []:
                doc = getattr(c, "text", None)
                doc = getattr(doc, "doc", None) or getattr(c, "doc", None)
                key = getattr(doc, "dockey", None) or getattr(doc, "docname", None) \
                    or getattr(doc, "citation", None)
                if key:
                    ids.append(str(key))
            if ids:
                return sorted(set(ids))
        return []


def verify_adapter(llm: str = "gpt-4o-mini") -> None:
    """Run the adapter on three toy documents and print what came back.

    Do this before wiring PaperQA2 into a real run. It costs a few cents and
    tells you in thirty seconds which of the NEEDS CHECKING spots are wrong.
    """
    from .schema import HUMAN, Document

    docs = [
        Document(id="A1", title="Vitamin D and bone density",
                 text="In a cohort of 400 adults, vitamin D supplementation raised bone mineral density.",
                 origin=HUMAN, generation=-1),
        Document(id="A2", title="Vitamin D trial, no effect",
                 text="A randomised trial of 900 adults found no change in bone mineral density.",
                 origin=HUMAN, generation=-1),
        Document(id="A3", title="Malaria transmission",
                 text="Malaria parasites are transmitted by Anopheles mosquitoes.",
                 origin=HUMAN, generation=-1),
    ]
    agent = PaperQAAgent(llm=llm)
    store = agent.build_index(docs)
    result = agent.answer(store, "Vitamin D supplementation increases bone mineral density.")
    print("verdict  :", result.verdict)
    print("parse_ok :", result.parse_ok)
    print("cited    :", result.cited_ids, "(expect A1 and/or A2, never A3)")
    print("text     :", (result.text or "")[:300])
    if not result.cited_ids:
        print("\n_extract_ids returned nothing. Print dir(response) and fix the attribute name.")
