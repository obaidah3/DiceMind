# DiceMind Stage 08–09 Final Acceptance Checklist

## Build-container checks already completed

- [x] Python syntax compilation for the app, source modules, scripts, and tests.
- [x] Engine unit tests: 12 passed, 0 failed.
- [x] All 180 saved model archives pass SHA-256 and ZIP CRC checks.
- [x] All 180 model archives declare Stable-Baselines3 2.9.2.
- [x] All 180 policy MLP input/output dimensions match their registry contracts.
- [x] All 180 model state dictionaries execute a deterministic synthetic PyTorch forward pass.
- [x] Archived action-probe parity: 15/15.
- [x] Stage 07 run matrix reconciles to 180 runs and 9,216,000 interactions.
- [x] Stage 07 statistical tables and provenance limitations are included.
- [x] Final report rendered and visually reviewed (6 pages).
- [x] Final presentation rendered and visually reviewed (15 slides).
- [x] Stage 07 remains explicitly marked Candidate Complete / Pending Independent Review.

## Required target-runtime smoke test

The build container did not include Streamlit or Stable-Baselines3 and had no package-install network access. Complete these runtime-only checks after installing `requirements.txt` in Colab or a local Python environment:

1. Run `PYTHONPATH=src python -m unittest discover -s tests -v`.
2. Run `PYTHONPATH=src python scripts/validate_release.py`.
3. Start the app with `streamlit run app.py`.
4. Open the Simulator and finish one manual Deterministic Core episode.
5. Load one saved policy for each advanced mode: Stochastic, Shield, Dynamic, and Competitive.
6. Confirm the selected model loads through Stable-Baselines3 2.9.2 and its observation/action dimensions match the selected environment.
7. Run one paired comparison with two policies on the same episode seed.
8. Open Benchmark Explorer and verify the official held-out Dynamic results are displayed from the supplied Stage 07 results CSV, not from newly generated demo boards.
9. Confirm the Model Library lists 180 saved advanced policies.
10. Keep the release isolated from `MyDrive/DiceMind`; do not overwrite historical approved stages.

## Stage 07 release limitation

Stage 07 is not marked Approved in this bundle. Its 180-run candidate evidence and QA are preserved, but the exact training-time loaded Runner cannot be conclusively identified because the historical Colab runtime history is unavailable. Do not remove this limitation from the academic report or release notes.

## Source boundary

The Stage 08 application is a standalone adapter reconstructed from the documented MDP and policy signatures because the submitted Stage 07 review archive did not include the canonical original environment source package. Its Dynamic demo boards are not the official Stage 05 held-out split.
