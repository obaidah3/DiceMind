# DiceMind User Guide

## Launch

Install the runtime requirements, then run:

```bash
streamlit run app.py
```

The browser workspace contains five sections in the left sidebar.

## 1. Simulator

1. Select an environment mode: Deterministic Core, Stochastic Dice, Shield, Dynamic Board, or Competitive vs Greedy Opponent.
2. Select board size 30, 50, or 100.
3. Set the episode seed. For Dynamic mode, set a separate dynamic-board seed.
4. Select Manual, Trained Model, Heuristic Baseline, Random Baseline, or BFS Shortest-Move Planner where available.
5. Press **Start / Reset Episode**.
6. For Manual mode, select an action and press **Step**. For an automated controller, press **Step** or **Run to finish**.
7. Review the live board, current position, opponent position, cumulative reward, event history, and terminal outcome.

Trained model inference is available for the four advanced modes. The deterministic core mode provides manual and baseline play; there is no deterministic model in the included 180-policy Stage 07 library.

## 2. Agent Comparison

Select an advanced mode, board size, episode seed, and two trained policy configurations. The app runs both policies on the same episode seed and (for Dynamic mode) the same demo-board seed. The result is a paired illustrative replay with trajectories and summary metrics. One matched episode is not a statistical benchmark; the benchmark tables use the Stage 07 multi-seed evaluation data.

## 3. Benchmark Explorer

Select a mode, board size, and metric. The page displays per-algorithm summaries over five independent training seeds and the corresponding Holm-adjusted pairwise comparisons. In Dynamic mode, it also displays the official Stage 07 held-out results, grouped across 100 held-out boards per size.

## 4. Model Library

Filter the 180 saved models by mode, board size, and algorithm. The registry includes training seed, expected observation dimension, action count, Stable-Baselines3 version, file size, and SHA-256.

## 5. Project & Reproducibility

Review the nine-stage roadmap, environment settings, install command, and provenance notes. The app clearly distinguishes the historical Stage 07 candidate from the new Stage 08 application adapter.

## Modes and controls

- **Deterministic:** choose a die (1–6).
- **Stochastic:** accept the visible die or use the one reroll token once.
- **Shield:** choose die 1–6, optionally requesting the single shield token. The token is consumed whenever requested, even if no snake is encountered.
- **Dynamic:** use a reproducible app-generated board. This board is a demonstration and not a member of the official Stage 05 data split.
- **Competitive:** the player moves first, then the deterministic greedy opponent. Player goal success has priority; an opponent reaching the goal ends the episode as a player loss.
