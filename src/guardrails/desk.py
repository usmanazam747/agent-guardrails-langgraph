"""Synthetic help-desk data and the tools on top of it. No real data anywhere."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar, Literal

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from rank_bm25 import BM25Okapi

KB = [
    (
        "kb-1",
        "Reset a password",
        "Users reset passwords at the self-service portal. After 3 failed tries the account locks for 15 minutes.",
    ),
    (
        "kb-2",
        "VPN setup",
        "Install the VPN client, sign in with your work account and pick the nearest gateway. Error 809 means UDP 500 is blocked.",
    ),
    (
        "kb-3",
        "Request new hardware",
        "Laptops are replaced every 4 years. File a ticket with the cost centre and the manager's approval.",
    ),
    (
        "kb-4",
        "Shared mailbox access",
        "Access to a shared mailbox needs the owner's approval. Allow one working day.",
    ),
    (
        "kb-5",
        "Printer offline",
        "Restart the print spooler, then re-add the printer by its queue name from the print server.",
    ),
]

Status = Literal["open", "closed"]


@dataclass
class Ticket:
    id: int
    title: str
    body: str
    status: Status = "open"
    resolution: str = ""


@dataclass
class Desk:
    tickets: dict[int, Ticket] = field(default_factory=dict)
    _next: int = 1

    @classmethod
    def seeded(cls) -> Desk:
        d = cls()
        d.create("Cannot connect to VPN", "Error 809 from home office.")
        d.create("Printer on floor 2 offline", "Queue shows 'offline' since Monday.")
        return d

    def create(self, title: str, body: str) -> Ticket:
        t = Ticket(self._next, title, body)
        self.tickets[t.id] = t
        self._next += 1
        return t

    def get(self, ticket_id: int) -> Ticket:
        if ticket_id not in self.tickets:
            raise KeyError(f"no ticket {ticket_id}")
        return self.tickets[ticket_id]

    def close(self, ticket_id: int, resolution: str) -> Ticket:
        t = self.get(ticket_id)
        t.status, t.resolution = "closed", resolution
        return t

    def list(self, status: Status) -> list[Ticket]:
        return [t for t in self.tickets.values() if t.status == status]


class BM25KB(BaseRetriever):
    """A LangChain retriever over the KB, scored with BM25 (no embeddings, no network)."""

    docs: list[Document]
    k: int = 2
    index: BM25Okapi

    model_config: ClassVar = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(self, query: str, *, run_manager: object = None) -> list[Document]:
        scores = self.index.get_scores(query.lower().split())
        ranked = sorted(zip(scores, self.docs, strict=True), key=lambda x: -x[0])
        return [d for score, d in ranked[: self.k] if score > 0]


def kb_retriever(k: int = 2) -> BM25KB:
    docs = [Document(page_content=f"{title}. {text}", metadata={"id": i}) for i, title, text in KB]
    index = BM25Okapi([d.page_content.lower().replace(".", " ").split() for d in docs])
    return BM25KB(docs=docs, k=k, index=index)
