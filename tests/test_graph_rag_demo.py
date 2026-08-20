from graph_rag_demo import Fact, KnowledgeGraph, answer


def test_graph_rag_follows_multiple_relationships():
    response, evidence = answer("Who leads the team maintaining Phoenix's database?")

    assert response == "Bob leads Team Delta, which maintains PostgreSQL."
    assert len(evidence) == 3
    assert evidence[-1] == Fact("Bob", "LEADS", "Team Delta")


def test_unknown_question_does_not_invent_an_answer():
    response, evidence = answer("What is the project's budget?")

    assert evidence == []
    assert response == "I could not find enough connected evidence to answer."


def test_disconnected_entities_have_no_path():
    graph = KnowledgeGraph([Fact("A", "KNOWS", "B")])

    assert graph.shortest_path("A", "Z") == []
