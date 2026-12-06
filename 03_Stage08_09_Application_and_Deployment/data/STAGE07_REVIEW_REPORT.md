# Stage 07 — Post-run Review Repair Report

**Status:** Candidate complete; independent approval still pending.

## Fixed and verified

- Training matrix: 180 runs × 51,200 interactions = 9,216,000 interactions.
- Models: 180/180 SHA-256 matches against both run results and the run manifest; all model ZIP CRC checks pass.
- Checkpoints: 4,680; evaluation episodes: 13,590.
- Training episodes: 1,106,226 rows, enriched with `run_id`, `mode`, `board`, `algorithm`, and `seed`; all 180 run-level row counts and interaction totals reconcile.
- Statistical summaries: 324 rows; 108 bounded rate rows. Eight rate intervals intersect the known [0, 1] parameter space. Their unbounded Student-t endpoints are retained in separate columns.
- QA: 43 PASS, 0 FAIL, 0 SKIP.
- Candidate Manifest: every listed file matches its byte length and SHA-256 in the generated review ZIP.

## Source identities

- Original lock-bound training runner: SHA-256 `65b5e4cc9ecbbd6496f3d5965324ee4637ed4d1cc62534c81143945127b16559`; unchanged and matches `candidate_lock.json`.
- Pre-repair analysis runner from the preceding review export: SHA-256 `6f0ce115c658fed2bb4a474ae0b5623d956b3692421693dc489b08637600ba26`; retained for audit.
- Corrected post-run analysis runner: SHA-256 `6c9edf965a59db75c80fc24bfbbd87d3a037824d22f3dc73aa37f4659746dbc0`; separate from the training source and its `run_selected_modes` entrypoint is disabled.
- Candidate Lock was not modified. The canonical `MyDrive/DiceMind` project was not modified.

## Statistical interpretation

The primary statistical unit remains an independently trained model seed (five seeds per algorithm/mode/board cell). Episodes and dynamic boards are nested observations, not additional independent trained models. Bounded intervals are the original seed-level Student-t intervals intersected with the valid parameter space; no resampling or sample-size inflation was introduced.

## Remaining limitation

This review archive preserves model files and their verified hashes/ZIP integrity. This packaging environment did not load the Stable-Baselines3 models for a fresh inference replay; the run records preserve the training-time saved-model replay verification flags. A separate independent approval is still required.
