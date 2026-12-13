# PaperMind

I built PaperMind as an evaluation-first scientific retrieval project over arXiv papers. My goal was not to make a flashy chatbot first. I wanted a repo where I could measure retrieval quality, compare design choices honestly, and iterate in small local stages without burning through compute.

I chose to start with arXiv metadata and abstracts because that gave me a controllable benchmark before adding the messier parts of full-text PDF parsing. I also split the project into `smoke` and `baseline` tiers because I wanted a workflow that is realistic for a grad student laptop plus a CUDA-enabled environment, not just a one-off demo run.

## What This Project Does

At a high level, this repository:

- builds a scientific paper corpus from arXiv exports
- creates a multi-family retrieval benchmark
- compares BM25, dense, hybrid, graph-based, and reranked retrieval
- trains a lightweight local reranker
- reports retrieval metrics like Recall@k, MRR, and nDCG

The interactive API and Streamlit app are still lightweight scaffolds. The strongest part of the project today is the offline retrieval benchmark and reranking pipeline.

## Current Benchmark Snapshot

My current strongest local benchmark run uses:

- `1000` processed papers
- `142` benchmark queries
- `806` qrels
- query families: `lexical_seed`, `author`, `method`, `concept`, `method_concept`, `category`

Best current results at `@10`:

| system | Recall@10 | MRR | nDCG@10 |
| --- | ---: | ---: | ---: |
| `hybrid_reranked` | `0.6263` | `0.6412` | `0.5707` |
| `bm25` | `0.6066` | `0.5614` | `0.5169` |

Local reranker snapshot:

- eval examples: `275`
- accuracy: `0.9164`
- average precision: `0.9058`

This benchmark derives its query and relevance labels from the arXiv corpus. In the staged baseline, 19 of 29 reranker evaluation query IDs also appear in training pairs. Treat the reranker scores and leaderboard as exploratory. A query-disjoint evaluation is needed to measure generalization.

BM25 is the strongest non-reranked approach in this run at Recall@10.

## Why I Built It This Way

- I wanted a benchmark-first RAG project instead of a demo-first one.
- I wanted to compare retrieval families directly rather than assume dense retrieval would win.
- I wanted stage runtimes to stay small enough that I could actually rerun experiments and learn from them.
- I wanted the repo to be honest about what is strong today. Right now, retrieval is the headline result. Generation is still secondary work.

## One-Shot Run

If the `papermind` conda environment already exists, the easiest way to reproduce the main retrieval benchmark is:

```powershell
.\run_resume_baseline.ps1
```

That wrapper calls:

```powershell
conda run -n papermind python scripts/run_resume_pipeline.py --preset baseline
```

The one-shot pipeline will:

1. prepare a clean staged workspace
2. build the 1k-paper corpus slice
3. build benchmark queries and qrels
4. build retrieval indices
5. run the base retrieval leaderboard
6. build reranker data and train the local reranker
7. rerun the reranked retrieval modes
8. write a final run summary

The main outputs land under `stage_runs/baseline/`, especially:

- `stage_runs/baseline/RESUME_RUN_SUMMARY.md`
- `stage_runs/baseline/eval/retrieval_leaderboard.md`
- `stage_runs/baseline/eval/retrieval_leaderboard.csv`
- `stage_runs/baseline/eval/retrieval_leaderboard_by_type.csv`

If I want to include the lightweight local generation pass as well, I run:

```powershell
.\run_resume_baseline.ps1 -WithGeneration
```

## Small-Stage Workflow

When I want to keep compute especially low, I use the staged workflow instead of the one-shot command.

Prepare a small workspace:

```powershell
conda run -n papermind python scripts/prepare_staged_run.py --preset smoke
```

Prepare the resume-grade workspace:

```powershell
conda run -n papermind python scripts/prepare_staged_run.py --preset baseline
```

The staged configs isolate corpus files, indices, eval outputs, and reranker artifacts so reruns stay clean.

## Project Structure

```text
src/papermind/ingestion     arXiv ingestion and corpus building
src/papermind/processing    chunking and lightweight entity extraction
src/papermind/graph         graph construction and traversal
src/papermind/retrieval     BM25, dense, hybrid, graph, and reranked retrieval
src/papermind/reranking     cross-encoder style reranker interfaces
src/papermind/training      reranker and generation training scaffolds
src/papermind/evaluation    query building, metrics, and experiment runners
scripts/                    reproducible CLI entrypoints
configs/                    experiment configs
tests/                      regression tests for the core pipeline
```

## Setup

### Conda

```bash
conda env create -f environment.yml
conda activate papermind
```

### Pip

```bash
pip install -r requirements.txt
pip install -e .
```

## Validation

The most useful local checks for me have been:

```powershell
conda run -n papermind pytest tests/test_query_builder.py tests/test_retrieval_benchmark.py tests/test_reranked_retrieval.py tests/test_generation_pipeline.py -q
```

## Limits and Next Steps

There are still a few clear gaps:

- generation quality is not yet strong enough to be the headline result
- the corpus currently uses metadata and abstracts, not full paper PDFs
- citation-aware evaluation is still weaker than I want
- the local reranker is intentionally lightweight and can still be improved with a stronger transformer-backed setup

The next version I want to build is a stronger citation-grounded benchmark over richer full-text inputs, while keeping the same small-stage reproducibility that made this version practical to iterate on.
