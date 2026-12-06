# DiceMind Stage 07 Candidate Workspace

**Status:** CANDIDATE — NOT APPROVED  
**Canonical project:** `MyDrive/DiceMind` (read-only)

This directory contains isolated Stage 07 Experimental Benchmarking outputs. It is intentionally separate from the canonical project directory.

- `candidate_lock.json` binds the candidate to the input manifest, runner, protocol, and runtime versions.
- `cache/` contains per-run compressed resumable records.
- `models/` contains trained Stable-Baselines3 policies.
- `artifacts/` contains run manifests, seed-level results, training episodes, checkpoints, evaluation episodes, baselines, statistical analyses, QA, and provenance.
- `DiceMind_Stage07_Review.zip` is the review bundle. It excludes `cache/` to reduce bundle size; the cache remains in this Drive folder.

A final QA pass is not approval. The candidate status remains `CANDIDATE_COMPLETE_PENDING_INDEPENDENT_REVIEW` until an independent review is completed. Do not merge or publish this candidate into `MyDrive/DiceMind` before that approval.

## Post-run review repair

- `artifacts/source/stage07_runner.py` is the original lock-bound training source; it is preserved byte-for-byte and still matches `candidate_lock.json`.
- `artifacts/source/stage07_analysis_runner.py` is a separate post-run derivative. It fixes Pandas `mode` column access, disables the training entrypoint, writes run metadata into training-episode exports, and applies bounded confidence intervals to rate metrics.
- `artifacts/advanced_training_episodes.csv.gz` now includes `run_id`, `mode`, `board`, `algorithm`, `seed`, and `run_order` on each of its 1,106,226 episode rows. The mapping was reconstructed from the original deterministic cache-export order and reconciled against all 180 run summaries and 51,200 interactions per run.
- `artifacts/advanced_statistical_summary.csv` retains unbounded Student-t endpoints in `ci95_unbounded_low/high`; reported intervals for success/loss/timeout rates intersect the known parameter space [0, 1]. The primary unit remains the independently trained model seed (n=5 per comparison cell).
- `artifacts/qa_results.csv` is valid CSV; the same QA records are also available in `artifacts/qa_results.json`.
- `artifacts/analysis_provenance.json`, `artifacts/training_episode_provenance_audit.json`, and `artifacts/postrun_review_checks.json` document the post-run transformation. No model retraining was performed. `candidate_lock.json`, original training source, models, and canonical project remain unchanged.

The candidate remains **NOT APPROVED** until independent approval. The review ZIP excludes cache files; the per-run provenance in the training-episode table is now self-contained.
