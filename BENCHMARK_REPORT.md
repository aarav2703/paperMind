# Benchmark Report

This report summarizes PaperMind's staged local retrieval benchmark.

This benchmark derives its query and relevance labels from the arXiv corpus. In the staged baseline, 19 of 29 reranker evaluation query IDs also appear in training pairs. Treat the reranker scores and leaderboard as exploratory. A query-disjoint evaluation is needed to measure generalization.

## Setup

- corpus: `1000` processed arXiv papers
- benchmark queries: `142`
- qrels: `806`
- metrics: `Recall@5`, `Recall@10`, `MRR`, `nDCG@k`
- run workspace: `stage_runs/baseline/`

## Query Families

The benchmark intentionally mixes several query types so the project is not judged only on exact title matching:

- `lexical_seed`
- `author`
- `method`
- `concept`
- `method_concept`
- `category`

## Overall Leaderboard

@ 5

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.5228 | 0.6412 | 0.5488 |
| bm25 | 0.4866 | 0.5614 | 0.4646 |
| graph | 0.4289 | 0.5278 | 0.4381 |
| graph_hybrid | 0.4352 | 0.5277 | 0.4233 |
| hybrid | 0.3874 | 0.4535 | 0.3571 |
| dense_reranked | 0.2412 | 0.3018 | 0.2377 |
| dense | 0.2044 | 0.2516 | 0.1982 |

@ 10

| mode | recall_at_k | mrr | ndcg_at_k |
| --- | ---: | ---: | ---: |
| hybrid_reranked | 0.6263 | 0.6412 | 0.5707 |
| bm25 | 0.6066 | 0.5614 | 0.5169 |
| graph | 0.4701 | 0.5278 | 0.4503 |
| graph_hybrid | 0.5653 | 0.5277 | 0.4793 |
| hybrid | 0.5688 | 0.4535 | 0.4330 |
| dense_reranked | 0.2880 | 0.3018 | 0.2500 |
| dense | 0.2714 | 0.2516 | 0.2206 |

## Key Takeaways

- `bm25` remains a strong sparse baseline and is difficult to beat on concept- and author-heavy queries.
- `hybrid_reranked` is now the best overall system on the improved benchmark.
- `hybrid` and `graph_hybrid` are particularly competitive on method-focused queries.
- `dense` alone is the weakest retriever in this benchmark setup.
- the current local reranker helps the hybrid pipeline substantially, but it does not rescue dense retrieval enough to justify `dense_reranked` as a headline result.

## Project Summary

Built and benchmarked a scientific literature retrieval system over 1k arXiv papers, comparing sparse, dense, hybrid, graph-based, and reranked retrieval. Designed a multi-family evaluation set with lexical, author, method, concept, and category queries, and ran an exploratory hybrid reranking comparison.

## Artifact References

- `stage_runs/baseline/eval/retrieval_leaderboard.md`
- `stage_runs/baseline/eval/retrieval_leaderboard.csv`
- `stage_runs/baseline/eval/retrieval_leaderboard_by_type.csv`
- `stage_runs/baseline/training_outputs/reranker_metrics.json`
