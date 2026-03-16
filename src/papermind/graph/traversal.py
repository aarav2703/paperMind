"""Graph traversal helpers for GraphRAG retrieval experiments."""

from __future__ import annotations

import networkx as nx

from papermind.graph import schema


def traverse_related_papers(graph: nx.MultiDiGraph, paper_id: str, depth: int = 2) -> list[str]:
    """Return neighboring paper ids up to a configured depth."""
    if paper_id not in graph:
        return []

    distances = multi_hop_paper_distances(graph, [paper_id], depth=depth)
    return sorted(distances)


def multi_hop_paper_distances(
    graph: nx.MultiDiGraph,
    seed_paper_ids: list[str],
    depth: int = 2,
    undirected_graph: nx.Graph | None = None,
) -> dict[str, int]:
    """Return minimum hop distances from one or more seed papers to paper nodes."""
    undirected = undirected_graph if undirected_graph is not None else graph.to_undirected()
    distances: dict[str, int] = {}

    for seed_paper_id in seed_paper_ids:
        if seed_paper_id not in undirected:
            continue
        path_lengths = nx.single_source_shortest_path_length(undirected, seed_paper_id, cutoff=depth)
        for node_id, distance in path_lengths.items():
            if node_id == seed_paper_id:
                continue
            node_type = graph.nodes[node_id].get("node_type")
            if node_type != schema.NODE_PAPER:
                continue
            current = distances.get(str(node_id))
            if current is None or distance < current:
                distances[str(node_id)] = int(distance)

    return distances
