from gnn_essay_grader.text_graph import Vocabulary, build_text_graph, tokenize


def test_tokenize_keeps_simple_english_words() -> None:
    assert tokenize("Students don't stop learning.") == ["students", "don't", "stop", "learning"]


def test_build_text_graph_has_nodes_and_edges() -> None:
    vocabulary = Vocabulary.build(["English writing needs clear ideas."])
    graph = build_text_graph(
        "English writing needs clear ideas.",
        vocabulary=vocabulary,
        score=8.0,
        window_size=2,
    )

    assert graph.x.shape[0] >= 1
    assert graph.x.shape[1] == 2
    assert graph.edge_index.shape[0] == 2
    assert graph.y.item() == 8.0
