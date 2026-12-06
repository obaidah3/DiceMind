# DiceMind — Interactive RL Lab & Final Release Candidate

**Project:** Smart Dice Board Game using Reinforcement Learning  
**Release:** Stage 08–09 Candidate  
**Runtime target:** Python 3.13, CPU inference  
**Saved policy format:** Stable-Baselines3 2.9.2 (`.zip` model archives)

DiceMind is a reinforcement-learning study built around a configurable Snakes & Ladders-style board game. This release brings the trained advanced-mode policies, benchmark results, interactive simulator, model comparison, reproducibility information, final report, and deployment instructions into one self-contained candidate bundle.

## What is included

- `app.py` — Streamlit application.
- `src/dicemind_app/engine.py` — standalone game-engine adapter implementing the documented transition contracts.
- `src/dicemind_app/agents.py` — CPU Stable-Baselines3 model loader with observation/action-space checks.
- `src/dicemind_app/visuals.py` — interactive board rendering.
- `models/` — all 180 Stage 07 advanced-mode model files and a model registry.
- `data/` — benchmark results, statistics, Stage 07 QA/provenance, and the preserved training/analysis runners.
- `tests/` — deterministic engine unit tests.
- `scripts/validate_release.py` — model, archive, MLP-forward, and benchmark-artifact validator.
- `docs/` — final project report, user guide, deployment guide, architecture, and provenance/limitations.
- `notebooks/08_09_Quickstart.ipynb` — Colab quickstart and release audit notebook.
- `DiceMind_Final_Presentation.pptx` — final project presentation.

## Quick start (local)

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`).

## Quick start (Google Colab)

1. Upload/extract this release bundle into a Drive folder named `DiceMind_Final_Release_Candidate`.
2. Open `notebooks/08_09_Quickstart.ipynb` from that folder.
3. Mount Drive and set the notebook working directory to the extracted bundle.
4. Run the dependency cell once, then run the Streamlit launch cell.
5. In Colab, use `google.colab.output.serve_kernel_port_as_window(8501)` to open the app.

## Application pages

1. **Simulator** — manual play, random baseline, one-step heuristic, BFS shortest-move planner where meaningful, and trained-policy play for the four advanced modes.
2. **Agent Comparison** — matched single-episode replay for two trained policies using the same seeds and environment setup. This is illustrative, not a substitute for the five-seed statistical comparison.
3. **Benchmark Explorer** — inspect Stage 07 five-seed results, held-out dynamic-board results, and Holm-adjusted pairwise comparisons.
4. **Model Library** — inspect the full set of 180 models and their shape, seed, version, and SHA-256 metadata.
5. **Project & Reproducibility** — roadmap, installation, and known limitations.

## Important source-boundary note

The uploaded Stage 07 review package contains the saved models, run data, protocol, QA, and Stage 07 runners. It does **not** contain the original `src/dicemind` environment package from the canonical project. The application therefore includes a **standalone adapter reconstructed from the documented transition rules and saved model signatures**. It is not represented as the original source implementation.

- Fixed reference-board transitions and BFS path lengths are covered by local unit tests.
- The app checks each selected model's observation dimension and action count before inference.
- The 180 saved policy state dictionaries were hash/ZIP checked and executed through their recorded MLP architecture in the build validation.
- Archived action probes matched 15/15 reconstructed observations across stochastic, shield, and competitive examples.
- A fresh `Stable-Baselines3 .load()` and Streamlit UI launch still need to be performed in the target Colab/local runtime after dependency installation.
- Dynamic demo boards in the simulator are newly generated application examples. They are **not** the official Stage 05 train/validation/test board pool. Use Benchmark Explorer for official Stage 07 held-out dynamic-board results.
- Stage 07 remains `CANDIDATE_COMPLETE_PENDING_INDEPENDENT_REVIEW` because its historical Colab runtime provenance could not be recovered. This bundle does not silently mark it Approved.

## Validation

From the project root:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python scripts/validate_release.py
```

The included release validation checks all model hashes and ZIP integrity, the saved SB3 version metadata, MLP input/output dimensions, a deterministic forward pass through each saved policy network, run-matrix coverage, interaction accounting, and benchmark artifact row counts.

## Scope

This release is a **Stage 08–09 Release Candidate**, not a claim that the canonical Drive project has been modified or deployed. It is isolated from the original `MyDrive/DiceMind` folder. Keep the approved historical stages unchanged and preserve the Stage 07 provenance limitation in any academic submission.

## Final submission documents

- `DiceMind_Final_Project_Report.docx` — formatted final academic report.
- `DiceMind_Final_Presentation.pptx` — 15-slide project presentation.
- `docs/FINAL_ACCEPTANCE_CHECKLIST.md` — completed build checks and the remaining target-runtime smoke test.
- `qa/STAGE08_09_QA_SUMMARY.json` — machine-readable QA and scope status.
