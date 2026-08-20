"""A tiny, dependency-free Graph RAG demo for beginners.

This deliberately uses templates instead of an LLM.  It teaches the Graph RAG
pipeline first; a real application can later replace ``generate_answer`` with
an LLM call and the in-memory graph with Neo4j.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class Fact:
    subject: str
    relation: str
    object: str


class KnowledgeGraph:
    def __init__(self, facts: list[Fact]) -> None:
        self.facts = facts

    def shortest_path(self, start: str, end: str) -> list[Fact]:
        """Return facts connecting two entities, following edges either way."""
        queue = deque([(start, [])])
        visited = {start}

        while queue:
            entity, path = queue.popleft()
            if entity == end:
                return path

            for fact in self.facts:
                if fact.subject == entity:
                    neighbour = fact.object
                elif fact.object == entity:
                    neighbour = fact.subject
                else:
                    continue

                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append((neighbour, path + [fact]))

        return []


FACTS = [
    Fact("Alice", "MANAGES", "Project Phoenix"),
    Fact("Project Phoenix", "USES", "PostgreSQL"),
    Fact("Team Delta", "MAINTAINS", "PostgreSQL"),
    Fact("Bob", "LEADS", "Team Delta"),
]


def retrieve(question: str, graph: KnowledgeGraph) -> list[Fact]:
    """Very small question parser + graph retriever for this learning example."""
    words = question.lower()
    start = "Project Phoenix" if "phoenix" in words else "Alice"

    # In production, an LLM/entity linker would understand the requested goal.
    if "who leads" in words or "leader" in words:
        return graph.shortest_path(start, "Bob")
    return []


def generate_answer(evidence: list[Fact]) -> str:
    """Generate an answer grounded only in the retrieved graph evidence."""
    if not evidence:
        return "I could not find enough connected evidence to answer."

    leader = next((f.subject for f in evidence if f.relation == "LEADS"), None)
    team = next((f.object for f in evidence if f.relation == "LEADS"), None)
    database = next((f.object for f in evidence if f.relation == "USES"), None)
    if leader and team and database:
        return f"{leader} leads {team}, which maintains {database}."
    return "The graph found a connection, but the answer template cannot express it."


def answer(question: str) -> tuple[str, list[Fact]]:
    graph = KnowledgeGraph(FACTS)
    evidence = retrieve(question, graph)
    return generate_answer(evidence), evidence


def main() -> None:
    question = input("Question: ").strip()
    response, evidence = answer(question)

    print("\n1. RETRIEVED SUBGRAPH")
    for fact in evidence:
        print(f"   ({fact.subject}) -[{fact.relation}]-> ({fact.object})")

    print("\n2. GENERATED ANSWER")
    print(f"   {response}")


if __name__ == "__main__":
    main()
