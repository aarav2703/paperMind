# Performance Audit

## Scope

This audit diagnoses where PaperMind spent time before optimization and records the post-fix results after introducing a shared retrieval workspace and artifact reuse.

Artifacts added for repeatable measurement:

- `scripts/profile_pipeline.py`
- `scripts/benchmark_pipeline.py`
- `src/papermind/utils/perf_audit.py`

Primary measured run:

- command: `python scripts/profile_pipeline.py --corpus-limit 300 --query-limit 50`
- base configs: `configs/retrieval_dev_1000.yaml`, `configs/training.yaml`, `configs/generation_base_hf_smoke.yaml`
- profiling output: `profiling/run_20260315_140653/`

Benchmark snapshot:

- command: `python scripts/benchmark_pipeline.py --corpus-limit 300 --query-limit 10 --embedding-docs 300 --retrieval-mode graph_hybrid`
- benchmark output: `profiling/benchmark_20260315_140539/benchmark.md`

Post-fix profiling run:

- command: `python scripts/profile_pipeline.py --corpus-limit 300 --query-limit 50`
- profiling output: `profiling/run_20260315_142501/`

Post-fix benchmark snapshot:

- command: `python scripts/benchmark_pipeline.py --corpus-limit 300 --query-limit 10 --embedding-docs 300 --retrieval-mode graph_hybrid`
- benchmark output: `profiling/benchmark_20260315_142340/benchmark.md`

Notes:

- `cProfile` is active and writes per-stage top-runtime and top-call-count reports.
- `line_profiler` and `memory_profiler` support were added to the profiling script, but both packages are not installed in the current local environment, so line-level and sampled RSS outputs are `n/a` in this audit.
- `run_finetuning` is not a runtime bottleneck in the current measurements; it failed on the sampled reranker dataset because the sampled train split did not contain both labels. That is a data-quality bug, not the source of the global slowdown.

## Implemented Fixes

Shared lifecycle management is now centralized in:

- `src/papermind/retrieval/workspace.py`

Key implementation changes:

- retrievers now share one process-wide `RetrievalWorkspace`
- embedding models are loaded once per process
- FAISS indices are loaded once per workspace and reused
- BM25 payloads are loaded once and reused across stages
- graph objects, undirected graph views, neighbor maps, and corpus lookup tables are cached in the workspace
- retriever registry injects the same workspace into dense, BM25, hybrid, graph, graph-hybrid, and reranked retrievers
- retrieval evaluation uses `retrieve_batch()` where available, so dense queries are encoded in batches
- artifact loaders validate persisted assets against corpus metadata and rebuild only when the corpus does not match

## Pipeline Diagram

```text
ingestion
  scripts/build_corpus.py
  -> CorpusBuilder.build
  -> load_arxiv_records | fetch_arxiv_api_records[_resumable]
  -> chunk_text
  -> write_jsonl

corpus build -> index construction
  scripts/build_index.py
  -> build_retrievers_from_config
  -> DenseRetriever.build_index
  -> BM25Retriever.build_index
  -> HybridRetriever.build_index
    -> DenseRetriever.build_index
    -> BM25Retriever.build_index
  -> GraphRetriever.build_index
    -> BM25Retriever.build_index
    -> PaperGraphBuilder.build
  -> GraphHybridFusionRetriever.build_index
    -> GraphRetriever.build_index
    -> HybridRetriever.build_index

benchmark generation
  scripts/build_eval_queries.py
  -> RetrievalBenchmarkBuilder.build
  -> _build_self_queries / _build_citation_queries / _build_semantic_queries
  -> extract_entities

retrieval evaluation
  scripts/run_retrieval_eval.py
  -> run_retrieval_benchmark
  -> build_retrievers_from_config
  -> retriever.build_index
  -> retriever.retrieve
  -> recall_at_k / mrr / ndcg_at_k

reranker dataset mining
  scripts/build_reranker_data.py
  -> build_reranker_examples
  -> build_retrievers_from_config
  -> retriever.build_index
  -> _mine_hard_negatives
  -> _stratified_split_examples

reranker training
  scripts/run_finetuning.py
  -> RerankerFineTuner.train
  -> _prepare_datasets
  -> build_reranker_examples
  -> _train_local_model | _train_transformer_model

SFT data generation
  scripts/build_sft_data.py
  -> build_instruction_sft_examples
  -> _single_paper_examples
  -> _compare_examples

LoRA / QLoRA training
  scripts/run_finetuning.py
  -> GenerationFineTuner.train
  -> _prepare_datasets
  -> build_instruction_sft_examples | build_grounded_qa_examples
  -> _load_model_and_tokenizer
  -> _tokenize_examples
  -> _apply_peft
  -> _build_trainer

generation evaluation
  scripts/run_generation_eval.py
  -> run_generation_benchmark
  -> load_yaml_config(retrieval_config_path)
  -> build_retrievers_from_config
  -> retriever.build_index
  -> GroundedGenerator.generate
```

## Pipeline Runtime Breakdown

Measured on 300 papers, 50 retrieval queries, 3 generation queries.

Successful-stage total: `87.75s`

| stage | runtime | percent of total |
| --- | ---: | ---: |
| `build_corpus` | `0.08s` | `0.09%` |
| `build_indices` | `15.88s` | `18.10%` |
| `run_retrieval_eval` | `46.37s` | `52.85%` |
| `build_reranker_data` | `19.50s` | `22.22%` |
| `run_generation_eval` | `5.92s` | `6.74%` |

`run_finetuning` failed on this sampled run with `ValueError: Reranker training requires at least one positive and one negative example.`

Interpretation:

- More than half of the measured runtime is already in retrieval evaluation alone.
- Another `40%+` is spent in index building and reranker hard-negative mining, both of which rebuild the same retrieval assets.
- Corpus construction itself is cheap on local JSONL inputs, so ingestion is not the main reason the repo feels slow once data already exists.

## Before/After Comparison

Baseline run:

- `profiling/run_20260315_140653/`

Post-fix run:

- `profiling/run_20260315_142501/`

Successful-stage total runtime:

- before: `87.75s`
- after: `13.17s`
- improvement: `84.99%` reduction, about `6.66x` faster

| stage | before | after | improvement |
| --- | ---: | ---: | ---: |
| `build_corpus` | `0.08s` | `0.06s` | `23.18%` |
| `build_indices` | `15.88s` | `8.64s` | `45.61%` |
| `run_retrieval_eval` | `46.37s` | `1.23s` | `97.35%` |
| `build_reranker_data` | `19.50s` | `1.38s` | `92.94%` |
| `run_generation_eval` | `5.92s` | `1.86s` | `68.50%` |

What changed most:

- retrieval evaluation collapsed from `46.37s` to `1.23s` because dense model and FAISS reloads were removed, dense queries were batched, and graph copies were cached
- reranker data mining dropped from `19.50s` to `1.38s` because it now reuses the same corpus, dense backend, BM25 payload, and graph assets instead of rebuilding them
- generation evaluation dropped from `5.92s` to `1.86s` because retrieval assets are reused and only the generation backend remains dominant
- index construction is still the largest post-fix stage because it is the one place that legitimately performs full dense corpus encoding

## Top Slow Functions

Values below come from `profiling/run_20260315_140653/` and `profiling/run_20260315_140459/`.
The full top-30 cProfile dumps are in:

- `profiling/run_20260315_140653/run_retrieval_eval_top_runtime.txt`
- `profiling/run_20260315_140653/build_reranker_data_top_runtime.txt`
- `profiling/run_20260315_140653/run_generation_eval_top_runtime.txt`

| function name | time | calls | avg time |
| --- | ---: | ---: | ---: |
| `run_retrieval_benchmark` | `27.09s` | `1` | `27.09s` |
| `GraphRetriever.retrieve` | `21.65s` | `100` | `216.5ms` |
| `multi_hop_paper_distances` | `20.76s` | `100` | `207.6ms` |
| `MultiDiGraph.to_undirected` | `20.57s` | `100` | `205.7ms` |
| `GraphHybridFusionRetriever.retrieve` | `15.55s` | `50` | `311.0ms` |
| `DenseRetriever.retrieve` | `13.89s` | `150` | `92.6ms` |
| `DenseRetriever._search_faiss` | `13.87s` | `150` | `92.5ms` |
| `DenseRetriever._load_sentence_transformer_backend` | `10.64s` | `153` | `69.5ms` |
| `DenseRetriever.build_index` | `9.14s` | `3` | `3.05s` |
| `build_reranker_examples` | `19.48s` | `1` | `19.48s` |
| `_mine_hard_negatives` | `15.92s` | `50` | `318.5ms` |
| `GroundedGenerator._load_pipeline` | `1.49s` | `3` | `497.7ms` |

High call-count indicators:

- `copy.deepcopy`: `6,457,038` calls during retrieval eval and `3,201,846` calls during reranker data mining.
- `dict.get` / `dict.update`: millions of calls in retrieval-heavy stages.
- `networkx` edge/view helpers: hundreds of thousands to millions of calls during graph expansion and graph copying.

This call-count pattern strongly suggests graph copying and repeated object reconstruction are significant overhead multipliers.

## Benchmark Snapshot

From `profiling/benchmark_20260315_140539/benchmark.md`:

| stage | time | throughput |
| --- | ---: | ---: |
| `corpus_build` | `0.0454s` | `6611.09 docs/s` |
| `embedding_per_1000_docs` | `2.9132s` | `102.98 docs/s` |
| `retrieval_latency` | `0.1401s` | `7.14 queries/s` |
| `reranker_inference_latency` | `0.0001s` | `151664.52 pairs/s` |

Interpretation:

- Dense encoding itself is not unusually slow for CPU inference on 300 docs.
- The slowdown comes from how often dense encoding, graph conversion, and retrieval assets are rebuilt or reloaded.
- The reranker inference path is not the current bottleneck because the repo is using a lightweight local/trained-local fallback, not a heavy transformer reranker in this run.

Post-fix benchmark snapshot from `profiling/benchmark_20260315_142340/benchmark.md`:

| stage | time | throughput |
| --- | ---: | ---: |
| `corpus_build` | `0.0236s` | `12723.73 docs/s` |
| `embedding_per_1000_docs` | `2.8844s` | `104.01 docs/s` |
| `retrieval_latency` | `0.0172s` | `58.05 queries/s` |
| `reranker_inference_latency` | `0.0001s` | `164676.82 pairs/s` |

Retrieval latency improved from `7.14 queries/s` to `58.05 queries/s`, about `8.13x`.

## Identified Bottlenecks

### Critical

1. Repeated dense model loading inside query-time search

- `src/papermind/retrieval/dense.py:166`
- `src/papermind/retrieval/dense.py:183`
- `src/papermind/retrieval/dense.py:224`

`_search_faiss()` and `_search_numpy_embeddings()` call `_load_sentence_transformer_backend()` every time `retrieve()` runs.
That means query-time dense search keeps rebuilding a `SentenceTransformer` backend instead of reusing one in memory.

2. Repeated FAISS index loading from disk inside query loops

- `src/papermind/retrieval/dense.py:176`

`faiss.read_index()` is called inside `_search_faiss()` per query.
This defeats the point of FAISS as an in-memory ANN/search structure.

3. Duplicate index rebuilds across composite retrievers and stages

- `src/papermind/evaluation/runners.py:36-38`
- `src/papermind/retrieval/hybrid.py:19-23`
- `src/papermind/retrieval/graph_retrieval.py:30-35`
- `src/papermind/retrieval/fusion.py:21-25`
- `src/papermind/reranking/dataset.py:35-36`

Dense, BM25, and graph indices are rebuilt multiple times:

- once in `build_indices`
- again in `run_retrieval_eval`
- again in `build_reranker_data`
- again in `run_generation_eval`
- and recursively inside `hybrid`, `graph`, and `graph_hybrid`

This is the single biggest architectural reason the pipeline feels much slower than it should.

### High Impact

4. Graph retrieval converts the full graph to undirected on every query

- `src/papermind/graph/traversal.py:21`

The profiler shows `MultiDiGraph.to_undirected` consuming `20.57s` over 100 graph retrieval calls in the measured retrieval evaluation run.
This is a pure per-query reconstruction cost.

5. Graph bonus scoring rebuilds neighbor sets repeatedly

- `src/papermind/retrieval/graph_retrieval.py:108-117`

`_shared_structure_bonus()` rebuilds `neighbors` and `seed_neighbors` sets for every candidate and seed combination.
That creates extra `O(C * S * degree)` work on top of the shortest-path traversal.

6. BM25 query-time scoring is full-corpus Python work

- `src/papermind/retrieval/bm25.py:62-78`

BM25 tokenization is cached, but every query still loops over every document in Python and sorts the full list.
This is roughly `O(Q * N log N)` and becomes expensive as queries and corpus size grow.

7. Hard-negative mining amplifies retrieval costs

- `src/papermind/reranking/dataset.py:35-36`
- `src/papermind/reranking/dataset.py:84-94`

`build_reranker_examples()` rebuilds retrievers and then calls them again for each query.
Because graph and dense retrieval are already inefficient, reranker data preparation inherits all of that overhead.

### Moderate

8. Resumable ingestion rewrites the full parquet snapshot every page

- `src/papermind/ingestion/arxiv.py:107-126`

Inside the page loop, `save_arxiv_metadata_parquet(metadata_rows, raw_parquet_path)` rewrites the entire collected dataset each time a page arrives.
That makes resumable ingestion increasingly IO-heavy as the corpus grows.

9. arXiv client currently sleeps twice between pages

- `src/papermind/ingestion/arxiv_client.py:86`
- `src/papermind/ingestion/arxiv_client.py:107`

`search()` sleeps between pages and `fetch_page()` also sleeps unconditionally.
This introduces an avoidable wall-clock penalty during API ingestion.

10. Generation SFT compare mining is quadratic

- `src/papermind/training/generation_data.py:146-150`

`_compare_examples()` performs a pairwise scan over the corpus.
This is not the current dominant runtime because `build_instruction_sft_examples()` usually exits early after single-paper examples, but it will become a bottleneck if `max_examples` or corpus size increases.

## Root Cause Analysis

The slowdown is not coming from one unusually expensive ML model call.
It is mostly self-inflicted orchestration overhead:

1. The same retrieval backends are rebuilt repeatedly instead of being built once and reused.

2. Dense retrieval reloads both the embedding model and the FAISS index inside query-time search, turning what should be a fast vector lookup into repeated model and disk initialization.

3. Graph retrieval reconstructs graph views and neighbor sets inside the hot query loop, so graph traversal cost scales poorly with query count.

4. BM25 and graph-heavy paths stay in Python loops over the full corpus rather than using more optimized retrieval primitives.

5. Hard-negative mining and generation evaluation compound the above problems because they invoke retrieval again after retrieval evaluation has already paid to build the same assets.

Inference from measured data:

- The measured retrieval benchmark already takes `46.37s` for only `50` queries over `300` documents.
- A naive linear extrapolation on query count alone would push that to about `92.7 minutes` for `6000` queries, even before accounting for the much larger real corpus (`9683` docs), graph size growth, and repeated stage-level rebuilds.
- In practice the full default pipeline can therefore drift into multi-hour territory.

## Complexity Analysis

| stage | approximate complexity | audit note |
| --- | --- | --- |
| corpus building | `O(N)` | one pass over records, local JSONL path is cheap |
| embedding generation | `O(N * E)` | batched correctly, but repeated too often |
| BM25 indexing | `O(N * L)` | tokenization and TF accumulation |
| graph construction | `O(N * H)` | one corpus pass plus heuristic entity extraction |
| retrieval evaluation | `O(Q * N log N)` plus dense/graph overhead | BM25 full scan, dense reloads, graph conversions |
| reranker dataset mining | `O(Q * R)` | each query calls multiple expensive retrievers |
| generation compare mining | `O(N^2)` | pairwise nested scan in `_compare_examples()` |

Quadratic or quasi-quadratic concerns:

- `_compare_examples()` is explicitly `O(N^2)`.
- resumable parquet rewriting trends toward quadratic IO in page count.
- graph retrieval is not formally quadratic in corpus size, but repeated graph conversion plus repeated set construction creates very poor scaling behavior under many queries.

## Recommended Fixes

### Critical (must fix)

1. Cache dense encoder instances and keep them on the retriever object instead of rebuilding them in `_search_faiss()` / `_search_numpy_embeddings()`.
2. Load the FAISS index once per retriever instance and reuse it across all queries.
3. Stop rebuilding dense, BM25, and graph indices in every stage. Build once, detect existing artifacts, and share them across composite retrievers.
4. Remove per-query `graph.to_undirected()` by caching an undirected graph view or precomputing the traversal structure once.

### High Impact

5. Precompute or cache seed/candidate neighbor sets used by `_shared_structure_bonus()`.
6. Replace Python BM25 scoring loops with a library-backed sparse retriever or at least avoid full sorting when only top-k is needed.
7. Reuse built retrieval assets during reranker hard-negative mining and generation evaluation instead of rebuilding them from scratch.
8. Avoid millions of `deepcopy()` calls during graph-heavy retrieval; most of that cost is coming from `networkx` graph copying and view materialization.

### Minor Improvements

9. In resumable arXiv ingestion, checkpoint incrementally instead of rewriting the full parquet on every page.
10. Remove the duplicate arXiv sleep so page fetches only incur the intended rate-limit delay once.
11. Guard `_compare_examples()` behind stricter caps or a more selective candidate-generation step before pairwise comparison.

## Correctness Validation

The optimized run was compared against the pre-fix run on the same bounded profiling inputs.

Files compared by hash:

- `profiling/run_20260315_140653/retrieval_workspace/eval/retrieval_metrics.csv`
- `profiling/run_20260315_142501/retrieval_workspace/eval/retrieval_metrics.csv`
- `profiling/run_20260315_140653/generation_workspace/eval/generation_predictions.jsonl`
- `profiling/run_20260315_142501/generation_workspace/eval/generation_predictions.jsonl`
- `profiling/run_20260315_140653/generation_workspace/eval/generation_metrics.csv`
- `profiling/run_20260315_142501/generation_workspace/eval/generation_metrics.csv`
- `profiling/run_20260315_140653/training_workspace/data/reranker_train.jsonl`
- `profiling/run_20260315_142501/training_workspace/data/reranker_train.jsonl`
- `profiling/run_20260315_140653/training_workspace/data/reranker_eval.jsonl`
- `profiling/run_20260315_142501/training_workspace/data/reranker_eval.jsonl`

Result:

- all compared files were byte-identical

Additional regression validation:

- `pytest tests/test_reranker_training.py tests/test_dense_and_hybrid.py tests/test_graph_retrieval.py tests/test_retrieval_benchmark.py tests/test_generation_pipeline.py tests/test_generation_training.py tests/test_reranked_retrieval.py tests/test_registry.py`
- result: `15 passed`

## Bottom Line

PaperMind is slow mainly because retrieval infrastructure is repeatedly rebuilt and reloaded, not because the local corpus or the baseline models are inherently too large.

The dominant issues are:

- repeated dense model loading
- repeated FAISS disk loads
- repeated dense/BM25/graph index rebuilds across stages
- per-query graph conversion and neighbor-set reconstruction
- full-corpus Python BM25 scoring in hot loops

Those are the fixes to prioritize before any broader architectural rewrite.

After the lifecycle refactor, the dominant remaining bottlenecks are:

- Python BM25 full-corpus scoring
- per-query shortest-path traversal in graph retrieval
- generation backend startup and tokenizer/model loading

The large redundant-work bottlenecks identified in the original audit are now eliminated or substantially reduced.
