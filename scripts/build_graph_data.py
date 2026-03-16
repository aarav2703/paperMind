"""Build graph artifacts from the processed paper corpus."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd
from tqdm.auto import tqdm

from papermind.graph.builder import PaperGraphBuilder
from papermind.processing.schema import PaperRecord
from papermind.utils.config import load_yaml_config
from papermind.utils.jsonl import read_jsonl
from papermind.utils.monitoring import StateWriter
from papermind.utils.monitoring import build_run_paths
from papermind.utils.monitoring import get_job_logger
from papermind.utils.monitoring import print_stage_banner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/retrieval.yaml")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    corpus_path = config.get("corpus", {}).get("processed_path", "data/processed/papers.jsonl")
    graph_path = config.get("retrieval", {}).get("graph", {}).get("graph_path", "data/graphs/paper_graph.pkl")
    graph_path_obj = Path(graph_path)
    nodes_path = str(graph_path_obj.with_name(f"{graph_path_obj.stem}_nodes.parquet"))
    edges_path = str(graph_path_obj.with_name(f"{graph_path_obj.stem}_edges.parquet"))
    log_path, state_path = build_run_paths("build_graph_data")
    logger = get_job_logger("papermind.build_graph_data", log_path)
    state = StateWriter(state_path)

    print_stage_banner(
        "Building graph data from processed papers",
        files_changed=["scripts/build_graph_data.py"],
        commands=[
            "python scripts/build_graph_data.py",
            f"Get-Content {log_path} -Tail 20",
            f"Get-Content {state_path}",
        ],
    )

    records = [PaperRecord.from_dict(row) for row in read_jsonl(corpus_path)]
    builder = PaperGraphBuilder()
    for index, record in enumerate(tqdm(records, desc="Adding papers to graph"), start=1):
        builder.add_paper(record)
        if index % 100 == 0:
            state.update(processed_records=index, total_records=len(records), graph_path=graph_path)
    graph = builder.graph

    with open(graph_path, "wb") as handle:
        pickle.dump(graph, handle)
    nodes = [{"node_id": node, **attrs} for node, attrs in graph.nodes(data=True)]
    edges = [{"source": source, "target": target, **attrs} for source, target, attrs in graph.edges(data=True)]
    pd.DataFrame(nodes).to_parquet(nodes_path, index=False)
    pd.DataFrame(edges).to_parquet(edges_path, index=False)
    state.update(
        processed_records=len(records),
        total_records=len(records),
        num_nodes=graph.number_of_nodes(),
        num_edges=graph.number_of_edges(),
        graph_path=graph_path,
        nodes_path=nodes_path,
        edges_path=edges_path,
        done=True,
    )
    logger.info("Wrote graph with %s nodes and %s edges", graph.number_of_nodes(), graph.number_of_edges())


if __name__ == "__main__":
    main()
