# Staged Runbook

PaperMind is easiest to stabilize if we run it as a sequence of small, isolated stages instead of one long job.

## Why

- keep each stage short enough to monitor
- catch bad configs early
- produce benchmark artifacts we can trust
- avoid wasting GPU time on a misconfigured later stage

## Presets

Prepare a staged workspace first:

```powershell
conda run -n papermind python scripts/prepare_staged_run.py --preset smoke
```

or

```powershell
conda run -n papermind python scripts/prepare_staged_run.py --preset baseline
```

This writes isolated configs and commands under:

- `stage_runs/smoke/`
- `stage_runs/baseline/`

Each stage workspace includes:

- `retrieval.yaml`
- `training.yaml`
- `generation.yaml`
- `COMMANDS.md`
- `stage_summary.json`

## Recommended Order

Run the commands from `COMMANDS.md` one at a time in this order:

1. `build_corpus`
2. `build_eval_queries`
3. `build_index`
4. retrieval evaluation for one mode at a time
5. `build_reranker_data`
6. `run_finetuning`
7. reranked retrieval evaluation
8. generation evaluation only after retrieval is stable

## Suggested Workflow

Start with `smoke` until every stage passes quickly.

Move to `baseline` only after:

- corpus build succeeds
- query build succeeds
- dense, BM25, and hybrid retrieval metrics are written cleanly
- reranker data builds without label issues

Use `baseline` for the metrics and benchmark table you will actually talk about on a resume.

## Resume-Focused Deliverables

The project becomes much stronger once we can show:

- baseline retrieval leaderboard across `bm25`, `dense`, `hybrid`, `graph`, `graph_hybrid`
- reranker delta versus baseline
- build time and query latency alongside quality metrics
- one stable benchmark tier that is cheap enough to rerun

## Current Guardrails

- staged generation is forced to `provider: local`
- staged generation uses `local_files_only: true`
- staged retrieval points reranker artifacts at the stage-local training output path
- stage configs are isolated from the main project artifacts
