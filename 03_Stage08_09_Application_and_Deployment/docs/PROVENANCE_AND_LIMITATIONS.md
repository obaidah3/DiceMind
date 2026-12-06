# Provenance, Validation, and Limitations

## Stage 07 evidence preserved in this release

- 180 advanced-mode trained models: DQN, PPO, A2C × four modes × three board sizes × five training seeds.
- 51,200 interactions per run; 9,216,000 interactions total.
- 4,680 checkpoints and 13,590 evaluation episodes.
- Candidate manifest and model SHA-256 entries from the uploaded Stage 07 review package.
- Stage 07 QA summary: 43 PASS, 0 FAIL, 0 SKIP.
- 324 advanced statistical-summary records and 324 pairwise-comparison records.
- Dynamic test-board result table: 100 held-out boards per board size and algorithm.

## Source-provenance limitation

The lock-bound Stage 07 training runner in the candidate archive has six Pandas column accesses written as `.mode` rather than `['mode']`. A separate corrected post-run analysis runner was created and used for reanalysis/QA. The historical Colab execution database was unavailable; the active in-memory history contained only diagnostic cells. Consequently, the exact code object loaded at the moment each of the 180 runs began cannot be proven after the fact.

The original runner and Candidate Lock are preserved byte-for-byte. The corrected analysis runner is a separate post-run derivative and does not contain a runnable training entrypoint. Stage 07 must remain marked **Candidate Complete — Pending Independent Review**, not Approved.

## Stage 08 adapter boundary

The Stage 07 review ZIP did not contain the canonical original `src/dicemind` package or the official Stage 05 dynamic-board pool. The app therefore reconstructs the written MDP contracts as an independent adapter:

- Core board maps and BFS paths were tested against the project specification.
- The app observation sizes and action counts match all 180 saved policy headers and network dimensions.
- All 180 saved MLP policy state dictionaries were executed through a manual PyTorch forward pass during release validation.
- Recorded action probes matched 15/15 reconstructed observations in Stochastic, Shield, and Competitive examples.
- Stable-Baselines3 itself is not installed in the packaging environment; the full `.load()` path must be confirmed after installing `requirements.txt` in Colab or a local Python runtime.
- Dynamic policy semantics are shape-checked and smoke-forwarded. The app generates separate demo boards; it does not claim to reconstruct the missing official Stage 05 dynamic board pool or reproduce the official held-out split.

## Statistical limitations

- The independent trained model seed (five seeds per algorithm/mode/board cell) is the primary inferential unit.
- Episodes and dynamic test boards are nested observations, not independent model-training replications.
- No advanced-mode algorithm pairwise result passed Holm correction; the smallest adjusted p-value was 0.2857.
- The displayed results support descriptive comparisons, not a universal claim that one algorithm is statistically superior.
- One-episode model-vs-model playback inside the app is illustrative and must not be reported as an inferential comparison.

## Runtime limitations

The packaging environment did not have Streamlit, Gymnasium, or Stable-Baselines3 installed and did not have internet access to install them. Python compilation, core engine unit tests, archived model-state hashing/shape checks, MLP forward tests, and benchmark-data checks were executed locally. The app launch and SB3 deserialization remain target-runtime acceptance steps.
