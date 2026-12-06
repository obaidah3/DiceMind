# Stage 08 Local QA Record

## Automated checks executed in the packaging environment

- Python compilation: `app.py`, all `src/dicemind_app/*.py`, and release scripts compiled successfully.
- Unit tests: 12/12 passed.
- Fixed-board shortest paths: N=30 → 3 moves, N=50 → 4 moves, N=100 → 8 moves, matching the project handoff.
- All five observation modes × three board sizes returned expected float32 observation dimensions.
- Reward and transition cases covered normal, ladder, snake, overshoot, goal, and shield-block behavior.
- Stochastic one-time reroll and depleted-resource behavior tested.
- Shield consumption and depleted-resource behavior tested.
- Competitive player-first priority and opponent terminal-loss behavior tested.
- Dynamic demo-board reproducibility and reachability tested.
- Episode horizon bound tested for all five modes.

## Model package validation

`python scripts/validate_release.py` completed with status PASS:

- 180/180 model archives matched the registry SHA-256 and file sizes.
- 180/180 model ZIP CRC tests passed.
- All model archives declare Stable-Baselines3 2.9.2.
- Every policy state dictionary passed input-layer and output-layer shape checks.
- Every policy state dictionary completed a deterministic PyTorch MLP forward pass on a synthetic observation.
- Saved action probes matched 15/15 reconstructed observations across Stochastic, Shield, and Competitive traces.
- 180 run records and 9,216,000 interaction count reconciled.
- 324 statistical summaries and 324 pairwise-comparison rows were found.
- Stage 07 QA is preserved as 43 PASS / 0 FAIL.

## Not run in this packaging environment

The packaging environment did not contain Streamlit, Gymnasium, or Stable-Baselines3 and did not have network access for dependency installation. As a result, a fresh `stable_baselines3.*.load()` and a live Streamlit browser session were not run here. These are explicit target-runtime smoke tests in `docs/DEPLOYMENT_GUIDE.md`, not represented as completed local checks.
