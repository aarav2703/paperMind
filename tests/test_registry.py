from papermind.retrieval.registry import build_retrievers_from_config


def test_registry_builds_requested_modes() -> None:
    config = {"retrieval": {"modes": ["dense", "bm25", "dense_reranked", "graph_hybrid"]}}
    retrievers = build_retrievers_from_config(config)
    assert set(retrievers) == {"dense", "bm25", "dense_reranked", "graph_hybrid"}
