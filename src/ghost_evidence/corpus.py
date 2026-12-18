"""The library of documents, versioned by round so a report can only see earlier ones.

Generation g sees the original corpus plus AI reports from generations before it.
This is what keeps the citation graph acyclic.
"""

from .schema import AI


class CorpusStore:
    def __init__(self, base_docs):
        self.docs = {d.id: d for d in base_docs}
        self.retracted = {}  # doc id -> first generation it is hidden from

    def add(self, docs):
        for d in docs:
            if d.id in self.docs:
                raise ValueError(f"duplicate document id {d.id}")
            self.docs[d.id] = d

    def retract(self, doc_id: str, from_generation: int):
        if doc_id not in self.docs:
            raise KeyError(doc_id)
        self.retracted[doc_id] = from_generation

    def is_visible(self, d, generation: int) -> bool:
        if d.origin == AI and d.generation >= generation:
            return False
        start = self.retracted.get(d.id)
        return start is None or generation < start

    def visible(self, generation: int) -> list:
        return [d for d in self.docs.values() if self.is_visible(d, generation)]

    def get(self, doc_id: str):
        return self.docs[doc_id]
