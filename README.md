<div align="center">

# DiceMind
<img width="1918" height="894" alt="Screenshot 2026-12-06 165721" src="https://github.com/user-attachments/assets/44ef651e-da2c-4557-96b0-8137b99fe503" />

### Smart Dice Board Game Powered by Reinforcement Learning

**A complete nine-stage reinforcement-learning project: from a formal game environment and classical baselines to deep RL, reward engineering, statistical benchmarking, and an interactive application.**

[![GitHub](https://img.shields.io/badge/GitHub-DiceMind-181717?logo=github)](https://github.com/obaidah3/DiceMind)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-1.4.0-7B61A8)](https://gymnasium.farama.org/)
[![Stable--Baselines3](https://img.shields.io/badge/Stable--Baselines3-2.9.2-2E8B57)](https://stable-baselines3.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Stages](https://img.shields.io/badge/Project_Stages-09%2F09_Approved-success)](#3-nine-stage-roadmap-and-approval)
[![Inference](https://img.shields.io/badge/Inference-CPU--Ready-blue)](#10-interactive-application)

**Project status: all nine stages completed and approved.**  
**Application status: operational; successful gameplay without reported errors has been confirmed in the project runtime.**

</div>

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Project at a Glance](#2-project-at-a-glance)
- [3. Nine-Stage Roadmap and Approval](#3-nine-stage-roadmap-and-approval)
- [4. Game Design and MDP Formulation](#4-game-design-and-mdp-formulation)
- [5. Environment Modes](#5-environment-modes)
- [6. Algorithms and Baselines](#6-algorithms-and-baselines)
- [7. Reward Engineering](#7-reward-engineering)
- [8. Experimental Design and Benchmarking](#8-experimental-design-and-benchmarking)
- [9. Results](#9-results)
- [10. Interactive Application](#10-interactive-application)
- [11. System Architecture](#11-system-architecture)
- [12. Repository Structure](#12-repository-structure)
- [13. Installation and Quick Start](#13-installation-and-quick-start)
- [14. Tests, QA, and Artifact Integrity](#14-tests-qa-and-artifact-integrity)
- [15. Reproducibility and Research Notes](#15-reproducibility-and-research-notes)
- [16. Documentation and Deliverables](#16-documentation-and-deliverables)
- [17. Troubleshooting](#17-troubleshooting)

---

## 1. Project Overview

**DiceMind** is an end-to-end reinforcement-learning laboratory built around a configurable Snakes & Ladders-style board game. The player starts at square `1`, chooses a die outcome, and attempts to reach the terminal square `N`. The environment adds progressively more challenging mechanics: stochastic dice, limited-use resources, changing board layouts, and a fixed competing opponent.

The project investigates more than whether an agent can finish the game. It studies how different learning methods behave under controlled interaction budgets, how rewards influence learning, how policies generalize to unseen boards, and how performance varies across board sizes and environment mechanics.

The completed workflow includes:

- A reproducible game environment and explicit Markov Decision Process (MDP) contract.
- Reference policies and planning oracles for interpreting learned performance.
- Tabular reinforcement learning with **Q-Learning** and **SARSA**.
- Deep reinforcement learning with **DQN**, **PPO**, and **A2C**.
- Four advanced environment modes and a frozen dynamic-board evaluation split.
- A reward ablation comparing the original reward, minimum-move reward, and Potential-Based Reward Shaping (PBRS).
- Multi-seed experimental benchmarking with confidence intervals, effect sizes, permutation tests, and Holm correction.
- A Streamlit application for playing, inspecting, comparing, and exploring trained agents.
- Colab and local deployment notebooks, QA records, a final academic report, and a presentation.

### Project workflow

```mermaid
flowchart TD
    A[Research Questions and MDP Design] --> B[Core Environment]
    B --> C[Classical Baselines]
    C --> D[Tabular RL: Q-Learning and SARSA]
    D --> E[Deep RL: DQN, PPO and A2C]
    E --> F[Advanced Environment Modes]
    F --> G[Reward Engineering]
    G --> H[Multi-Seed Experimental Benchmarking]
    H --> I[Interactive Streamlit Application]
    I --> J[Documentation, QA and Deployment]
```

---

## 2. Project at a Glance

| Area | Implementation / Result |
|---|---|
| Game | Configurable Snakes & Ladders-style board game |
| Board sizes | 30, 50, and 100 squares |
| Core action | Select a die outcome from 1 to 6 |
| Discount factor | `gamma = 0.97` |
| Episode horizon | `2N` decisions |
| Classical planning references | BFS, Stationary Value Iteration, finite-horizon Dynamic Programming |
| Tabular RL | Q-Learning, SARSA |
| Deep RL | DQN, PPO, A2C |
| Advanced modes | Stochastic, Shield, Dynamic, Competitive |
| Stage 03 training | 30 independent runs |
| Stage 04 training | 45 independent runs |
| Stage 06 reward comparison | 90 comparison records; 60 new runs |
| Stage 07 advanced benchmark | 180 independent training runs |
| Stage 07 interactions | 9,216,000 |
| Stage 07 checkpoints | 4,680 |
| Stage 07 evaluation episodes | 13,590 |
| Saved advanced policies | 180 (60 per algorithm) |
| Model format | Stable-Baselines3 ZIP archives |
| Saved-model SB3 version | `2.9.2` |
| Training device | CPU |
| Application inference | CPU; selected policies are loaded lazily and cached |
| Interactive UI | Streamlit + Plotly |
| Project stages | 9 of 9 completed and approved |

---

## 3. Nine-Stage Roadmap and Approval

All nine stages are completed and approved in the project's final status.

| Stage | Name | Main work and deliverables | Status |
|---:|---|---|---|
| 01 | Research & Project Design | Problem definition, research objectives, game formulation, MDP design, scope, and design QA. | **Approved** |
| 02 | Environment Engineering | Core board environment, state/action/transition contract, reward handling, termination rules, and environment integration. | **Approved** |
| 03 | Classical RL & Baselines | Random and heuristic references, BFS and planning oracles, Q-Learning, SARSA, and fixed-board experiments. | **Approved** |
| 04 | Deep Reinforcement Learning | DQN, PPO, and A2C training on fixed boards; 45 runs across three board sizes and five seeds. | **Approved** |
| 05 | Advanced Environment Engineering | Stochastic dice, shield resource, dynamic boards, competitive mode, environment contracts, and 1,050 dynamic boards. | **Approved** |
| 06 | Reward Engineering | Original reward, minimum-moves reward, PBRS, paired ablation analysis, checkpoints, Q-tables, and trained models. | **Approved** |
| 07 | Experimental Benchmarking | 180-run advanced-mode matrix, held-out dynamic-board tests, model archive, statistical summaries, pairwise comparisons, and QA. | **Approved** |
| 08 | Interactive Application | Streamlit simulator, trained-agent comparison, benchmark explorer, model library, and reproducibility workspace. | **Approved** |
| 09 | Documentation & Deployment | Final report, presentation, user and deployment guides, Colab quickstart, validation scripts, and release documentation. | **Approved** |

### Roadmap overview

```mermaid
flowchart LR
    S1[01 Research<br/>and Design] --> S2[02 Environment<br/>Engineering]
    S2 --> S3[03 Classical RL<br/>and Baselines]
    S3 --> S4[04 Deep RL]
    S4 --> S5[05 Advanced<br/>Environments]
    S5 --> S6[06 Reward<br/>Engineering]
    S6 --> S7[07 Experimental<br/>Benchmarking]
    S7 --> S8[08 Interactive<br/>Application]
    S8 --> S9[09 Documentation<br/>and Deployment]
```

> **Status note:** This top-level README records the final project status: **Stages 01–09 are approved**. Some archived review or build documents inside the historical release snapshot retain the labels that were present when those files were originally generated. Those labels are historical metadata; they do not replace the final status stated here.

---

## 4. Game Design and MDP Formulation

### 4.1 Board and objective

The board contains positions `1, 2, ..., N`.

- Initial player position: `1`.
- Goal position: `N`.
- Legal die outcomes: `1` through `6`.
- A move can activate one snake or one ladder.
- Chained snake/ladder jumps are **not** applied within the same transition.
- Reaching `N` is a true terminal event.
- Reaching the external episode horizon (`2N` decisions) is a timeout/truncation, not a successful terminal transition.

The deterministic core observation is an `N`-dimensional `float32` one-hot vector representing the player's current position.

### 4.2 MDP definition

The environment follows the standard MDP tuple:

$$
\mathcal{M} = (\mathcal{S}, \mathcal{A}, P, R, \gamma)
$$

where:

- `S` is the state space, extended in advanced modes to represent the die, resource availability, board map, or opponent state.
- `A` is the mode-specific action space.
- `P(s' | s, a)` is the transition model, deterministic in the core mode and stochastic or mode-dependent in extended settings.
- `R(s, a, s')` is the event-based reward function.
- `gamma = 0.97` is the discount factor.

The external horizon is `2N` decisions. The goal is terminal; horizon exhaustion is a truncation. Keeping these cases separate is important for correct value targets and evaluation.

### 4.3 Core transition flow

```mermaid
flowchart TD
    A([Start / Current State]) --> B[Observe Player Position]
    B --> C[Choose Die: 1-6]
    C --> D[Apply Die Movement]
    D --> E{Overshoot N?}
    E -->|Yes| F[Remain in Current Position<br/>Reward -10]
    E -->|No| G[Resolve Landing Square]
    G --> H{Landing Event?}
    H -->|Ladder| I[Move to Ladder Destination<br/>One Jump Only]
    H -->|Snake| J[Move to Snake Destination<br/>One Jump Only]
    H -->|Normal| K[Keep Landing Position]
    F --> L{At Goal?}
    I --> L
    J --> L
    K --> L
    L -->|Yes| M([Terminal Goal<br/>Reward +100])
    L -->|No| N{Horizon Reached?}
    N -->|Yes| O([Truncated Episode])
    N -->|No| B
```

### 4.4 Original core reward

| Transition event | Next state | Reward |
|---|---|---:|
| Normal landing | Landing square | `-1` |
| Ladder landing | Ladder destination (one jump) | `+20` |
| Snake landing | Snake destination (one jump) | `-20` |
| Overshoot beyond `N` | Remain at current position | `-10` |
| Reach goal `N` | Terminal goal | `+100` |

The goal reward overrides the ordinary landing-event reward. In Shield mode, a successfully shielded snake landing leaves the player on the snake head and receives the normal-step reward.

### 4.5 Fixed reference boards

<p align="center">
<img width="1548" height="756" alt="dynamic_heldout_success" src="https://github.com/user-attachments/assets/cbe307f2-e675-44c9-a256-27173ae3ef3f" />
<img width="1548" height="756" alt="competitive_win_rate" src="https://github.com/user-attachments/assets/d986961e-8dcf-49ca-8632-af2492d288a7" />
<img width="1548" height="756" alt="core_discounted_return" src="https://github.com/user-attachments/assets/84a6171d-bae3-4e98-a19c-95d0281f8099" />
</p>


The following fixed board maps are the project reference boards used by the core experiments and planning oracles.

| Board size | Snakes (head → tail) | Ladders (bottom → top) | BFS minimum moves | Finite-horizon DP return |
|---:|---|---|---:|---:|
| 30 | `14→5`, `22→11`, `28→17` | `3→12`, `8→19`, `16→25` | 3 | 133.4900 |
| 50 | `14→5`, `23→10`, `34→21`, `42→29`, `48→37` | `3→12`, `8→20`, `17→30`, `27→39`, `36→46` | 4 | 149.4853 |
| 100 | `17→6`, `29→13`, `38→22`, `49→32`, `61→44`, `74→53`, `87→66`, `97→79` | `3→15`, `9→26`, `19→35`, `31→47`, `43→59`, `55→72`, `68→84`, `81→94` | 8 | 150.610174 |

**Important distinction:** BFS minimizes the number of moves. Finite-horizon dynamic programming optimizes discounted return under the reward and horizon definition. These are different objectives and their reference values must not be interchanged.

---

## 5. Environment Modes

<img width="567" height="349" alt="Screenshot 2026-12-06 165801" src="https://github.com/user-attachments/assets/9117b856-20de-4f2f-81bb-55b6d218acbd" />
<img width="303" height="895" alt="Screenshot 2026-12-06 165744" src="https://github.com/user-attachments/assets/263f03f7-8de9-432e-b7a2-f661c3acce54" />
<img width="1100" height="385" alt="board_30" src="https://github.com/user-attachments/assets/6b9ac19e-679f-44a8-b780-8833fa9bab97" />
<img width="1100" height="450" alt="board_50" src="https://github.com/user-attachments/assets/d991c386-b85d-4b61-bcc3-94a7da734cb7" />
<img width="1100" height="901" alt="board_100" src="https://github.com/user-attachments/assets/f0c797c9-6325-441c-b9d2-7187ab7d4e36" />



DiceMind progresses from a deterministic single-player environment to four advanced variants.

### 5.1 Deterministic Core

The agent observes the player's board position and chooses one die outcome from `1` to `6`. The board map is fixed for the episode. This mode is used for core baselines and fixed-board learning experiments.

### 5.2 Stochastic Dice

A die value is sampled and shown to the agent. The agent chooses whether to:

1. Accept the visible die result; or
2. Use the single reroll token available for that episode.

The reroll is immediate, and only one reroll is available per episode. A reroll request after the resource has been depleted receives the configured invalid-resource penalty.

### 5.3 Shield

The action space contains 12 actions:

- Six normal die choices (`1`–`6`).
- Six die-plus-shield-request choices (`1`–`6` with a shield request).

The shield token is consumed whenever requested, even when the move does not encounter a snake or overshoots the board. When a shielded move lands on a snake head, the player remains on that head rather than descending to the tail and receives the normal-step reward. A request after depletion receives the invalid-resource penalty.

### 5.4 Dynamic Board

A board is sampled and held fixed for the entire episode. The official Stage 05 split contains, for each board size:

- 200 training boards.
- 50 validation boards.
- 100 held-out test boards.

Across the three board sizes this is **1,050 boards** in total. All generated boards in the official pool were checked for reachability to the goal. The 100-board test set is held out from policy selection and hyperparameter tuning.

The Streamlit simulator can generate reproducible demonstration boards. Those application demos are separate from the official Stage 05/Stage 07 held-out benchmark boards.

### 5.5 Competitive vs. Greedy Opponent

The learning agent acts first, followed by a fixed deterministic greedy opponent. The opponent's tie-break order is:

1. Immediate reward.
2. Progress toward the goal.
3. Smaller die outcome.

Player goal success has priority. If the opponent reaches the goal, the player's turn reward is replaced with `-100` and the episode ends as a player loss. This is a **single-agent RL problem against a fixed opponent**, not multi-agent reinforcement learning (MARL).

### 5.6 Observation and action interfaces

The application validates model input/output dimensions against the selected mode and board size before inference.

| Mode | Observation dimension | Discrete action count |
|---|---:|---:|
| Deterministic Core | `N` | 6 |
| Stochastic | `N + 8` | 2 |
| Shield | `N + 2` | 12 |
| Dynamic | `2N + 1` | 6 |
| Competitive | `2N + 1` | 6 |

For `N ∈ {30, 50, 100}`, these contracts are checked against the 180-entry model registry and the saved policy-network dimensions.

---

## 6. Algorithms and Baselines

### 6.1 Planning and non-learning references

| Method | Purpose |
|---|---|
| Random policy | Non-learning baseline for action selection. |
| One-step heuristic | Greedy, local decision baseline based on immediate transition information. |
| BFS shortest-move planner | Finds a minimum-move path on a known fixed board. |
| Stationary Value Iteration | Planning reference for a stationary discounted MDP. |
| Finite-horizon Dynamic Programming | Return-optimal reference under the finite episode horizon. |

BFS is a move-count oracle; finite-horizon DP is a discounted-return oracle. Neither should be described as the other.

### 6.2 Tabular reinforcement learning

**Q-Learning** is an off-policy temporal-difference control method:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma\max_{a'}Q(s',a') - Q(s,a)\right]
$$

**SARSA** is an on-policy temporal-difference control method:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha\left[r + \gamma Q(s',a') - Q(s,a)\right]
$$

Both methods are included in the classical baseline/training workflow. Stage 03 contains 30 independent runs: two algorithms × three board sizes × five seeds, with 51,200 interactions per run.

### 6.3 Deep reinforcement learning

| Algorithm | Main learning idea | Role in DiceMind |
|---|---|---|
| DQN | Value-based deep Q-learning with a neural Q-function. | Discrete action-value learning. |
| PPO | Policy optimization using a clipped policy update. | On-policy policy-gradient comparison. |
| A2C | Advantage Actor-Critic with synchronized actor/critic updates. | Actor-critic comparison. |

The recorded Stage 04/Stage 07 SB3 policy architecture is an MLP with **two hidden layers of 64 units and ReLU activations**. Training uses CPU execution and a single environment per run in the Stage 07 protocol.

Stage 04 contains 45 independent runs: three deep-RL algorithms × three board sizes × five seeds, with 51,200 interactions per run.

---

## 7. Reward Engineering

Stage 06 evaluates whether alternative reward definitions change learning speed and final policy outcomes. The comparison focuses on Q-Learning and DQN.

### 7.1 Compared reward schemes

**1. Original reward**

The event-based reward table in [Section 4.4](#44-original-core-reward) is used as the original evaluation scale.

**2. Minimum-moves reward**

$$
R_{\text{moves}}(s,a,s') = -1
$$

A reward of `-1` is applied to every decision, including the goal transition. The objective directly penalizes the number of decisions taken.

**3. Potential-Based Reward Shaping (PBRS)**

$$
R'(s,a,s') = R(s,a,s') + \gamma\Phi(s') - \Phi(s)
$$

with

$$
\Phi(s) = -20\frac{N-s}{N-1}
$$

The goal potential is zero. Timeout and truncation handling remain explicit; the project does not claim finite-horizon policy invariance without the required terminal correction.

### 7.2 Stage 06 experiment summary

| Item | Count / result |
|---|---:|
| Comparison records | 90 |
| Reused original-reward controls | 30 |
| New alternative-reward runs | 60 |
| New environment interactions | 3,072,000 |
| Checkpoints | 2,340 |
| New DQN models | 30 |

The reported final policies achieved success and the BFS-minimum move count under the final outcome summary. Minimum-moves reward accelerated DQN convergence on the tested boards but slowed Q-Learning. PBRS effects were not consistent. No reward comparison remained significant after Holm adjustment; the minimum adjusted p-value was `0.75`.

Final reward-scheme outcomes are compared on the original reward scale; raw shaped training rewards are not compared as if they were directly equivalent.

---

## 8. Experimental Design and Benchmarking

Stage 07 evaluates the three deep-RL algorithms across all four advanced modes and all three board sizes.

### 8.1 Training matrix

$$
3\ 	ext{algorithms} \times 4\ 	ext{modes} \times 3\ 	ext{board sizes} \times 5\ 	ext{seeds} = 180\ 	ext{runs}
$$

| Dimension | Values |
|---|---|
| Algorithms | DQN, PPO, A2C |
| Modes | Stochastic, Shield, Dynamic, Competitive |
| Board sizes | 30, 50, 100 |
| Independent training seeds | 42, 123, 2026, 27182, 31415 |
| Interactions per run | 51,200 |
| Total runs | 180 |
| Total new interactions | 9,216,000 |
| Checkpoint interval | 2,048 interactions |
| Checkpoints per run | 26, including interaction 0 and 51,200 |
| Total checkpoints | 4,680 |
| Environment count | 1 per run |
| Training device | CPU |
| Policy network | MLP, 2 × 64, ReLU |

### 8.2 Evaluation protocol

| Mode | Evaluation design |
|---|---|
| Stochastic | 100 evaluation episodes per trained model using a common deterministic evaluation seed bank. Includes success, timeout, moves, reward, discounted return, reroll use, invalid requests, and gap from the finite-horizon stochastic-DP reference. |
| Shield | One deterministic rollout per trained model on the frozen core board. Reports success, timeout, moves, reward, shield use, prevented snake descents, and gap from the finite-horizon shield-DP reference. |
| Dynamic | 50 training-split diagnostic boards, all 50 validation boards, and all 100 held-out test boards per model and board size. The held-out test split is not used for tuning or model selection. |
| Competitive | One deterministic rollout per trained model against the frozen greedy opponent. This is a single-agent policy-versus-fixed-opponent evaluation. |

The benchmark reanalyses the previously completed Stage 03/04 fixed-board runs and Stage 06 reward comparisons; those historical runs are not retrained as part of Stage 07.

### 8.3 Statistical analysis

The independent statistical unit is the **independently trained model seed**: five models per algorithm/mode/board cell. Episodes, dynamic boards, and checkpoints are repeated or nested observations; they are not additional independent training replications.

The analysis includes:

- Seed-level raw results.
- Mean, standard deviation, median, and interquartile range.
- Student-t 95% confidence intervals where estimable.
- Exact two-sided permutation tests for algorithm contrasts at the model-seed level.
- Hedges' `g` effect sizes.
- Holm correction within metric families.
- Paired seed-level analysis for the Stage 06 reward comparisons.
- Explicit accounting of training time and failures/timeouts.

The official held-out dynamic test boards are excluded from policy selection and hyperparameter tuning.

### 8.4 Benchmark pipeline

```mermaid
flowchart TD
    A[Approved Stage 01-06 Inputs] --> B[Manifest and Runtime Audit]
    B --> C[Freeze Candidate Lock and Protocol]
    C --> D[Preflight Environment Checks]
    D --> E[180 Independent Training Runs]
    E --> F[Checkpoint and Evaluation Records]
    F --> G[Save 180 SB3 Policies]
    G --> H[Hash, ZIP and Manifest Verification]
    H --> I[Seed-Level Statistical Summaries]
    I --> J[Permutation Tests and Holm Correction]
    J --> K[Benchmark Tables, Plots and Model Registry]
    K --> L[Interactive Benchmark Explorer]
```

---

## 9. Results

The result values below are seed-level summaries from the supplied project result records. Advanced-mode values are means over five independently trained seeds. They are descriptive results and should not be interpreted as proof of universal algorithm superiority.

### 9.1 Core fixed-board benchmark

All 15 algorithm/board summaries report a 100% final success mean.

| Board `N` | Algorithm | Success mean | Mean moves | Mean discounted return | Converged fraction |
|---:|---|---:|---:|---:|---:|
| 30 | Q-Learning | 1.00 | 3.0 | 133.4900 | 1.00 |
| 30 | SARSA | 1.00 | 3.0 | 133.4900 | 1.00 |
| 30 | DQN | 1.00 | 3.0 | 133.4900 | 1.00 |
| 30 | PPO | 1.00 | 3.2 | 132.4891 | 0.80 |
| 30 | A2C | 1.00 | 3.8 | 129.9093 | 0.40 |
| 50 | Q-Learning | 1.00 | 4.0 | 149.4853 | 1.00 |
| 50 | SARSA | 1.00 | 4.0 | 149.4853 | 1.00 |
| 50 | DQN | 1.00 | 4.0 | 149.4853 | 1.00 |
| 50 | PPO | 1.00 | 5.0 | 144.1559 | 0.20 |
| 50 | A2C | 1.00 | 5.4 | 142.1172 | 0.00 |
| 100 | Q-Learning | 1.00 | 8.0 | 150.6102 | 1.00 |
| 100 | SARSA | 1.00 | 9.0 | 149.7353 | 1.00 |
| 100 | DQN | 1.00 | 8.0 | 150.6102 | 1.00 |
| 100 | PPO | 1.00 | 9.0 | 148.5025 | 0.80 |
| 100 | A2C | 1.00 | 9.4 | 147.5393 | 0.80 |

The fixed-board BFS minimums are 3, 4, and 8 moves for board sizes 30, 50, and 100 respectively. Q-Learning and DQN match those minimums at all three sizes. SARSA matches on 30 and 50, and averages one additional move on the 100-square board. DQN's mean discounted return matches the finite-horizon DP reference on all three boards.

![Core benchmark mean discounted return](releases/stage08_09_release_candidate/docs/assets/core_discounted_return.png)

### 9.2 Advanced-mode success rates

All values below are mean success rates across five trained seeds. Dynamic values use the official held-out test set of 100 boards per size.

| Mode | Board `N` | DQN | PPO | A2C |
|---|---:|---:|---:|---:|
| Stochastic | 30 | 93.6% | 100.0% | 100.0% |
| Stochastic | 50 | 98.4% | 100.0% | 100.0% |
| Stochastic | 100 | 100.0% | 100.0% | 100.0% |
| Shield | 30 | 100.0% | 100.0% | 100.0% |
| Shield | 50 | 100.0% | 100.0% | 100.0% |
| Shield | 100 | 100.0% | 100.0% | 100.0% |
| Dynamic (held-out) | 30 | 96.8% | 97.0% | 92.2% |
| Dynamic (held-out) | 50 | 91.8% | 85.4% | 73.6% |
| Dynamic (held-out) | 100 | 79.6% | 42.0% | 48.4% |
| Competitive | 30 | 100.0% | 80.0% | 100.0% |
| Competitive | 50 | 100.0% | 80.0% | 100.0% |
| Competitive | 100 | 100.0% | 60.0% | 0.0% |

![Dynamic held-out board success](releases/stage08_09_release_candidate/docs/assets/dynamic_heldout_success.png)

![Competitive mode win rate](releases/stage08_09_release_candidate/docs/assets/competitive_win_rate.png)

### 9.3 Statistical interpretation

| Analysis | Records | Result |
|---|---:|---|
| Advanced pairwise comparisons | 324 | No comparison passed Holm correction |
| Minimum advanced Holm-adjusted p-value | — | 0.2857 |
| Reward-ablation adjusted comparisons | — | No adjusted comparison below 0.05 |
| Minimum reward-ablation Holm-adjusted p-value | — | 0.75 |

The five-seed design limits statistical power. Checkpoints, episodes, and dynamic boards are nested within trained models and are not independent training seeds. The data supports descriptive comparisons; it does not establish a universal winner among DQN, PPO, and A2C.

---

## 10. Interactive Application

<img width="669" height="799" alt="agent-comparison" src="https://github.com/user-attachments/assets/a93ab6cd-f720-4f30-a810-4b2580f68bcd" />

The Stage 08 application is a Streamlit-based interactive lab. It brings game play, trained-agent inference, benchmark inspection, and model metadata into a single browser interface.

### 10.1 Application workspaces

<img width="1618" height="896" alt="Screenshot 2026-12-06 171902" src="https://github.com/user-attachments/assets/47e7b571-8f6e-4045-acfa-025f8de45e77" />
<img width="1616" height="557" alt="Screenshot 2026-12-06 171918" src="https://github.com/user-attachments/assets/770eb72e-31d5-4f8d-8f75-cc4293342bd0" />

| Workspace | What it does |
|---|---|
| **Simulator** | Manual play, trained-policy play, random baseline, one-step heuristic, BFS planner where applicable, board rendering, event history, rewards, and episode outcomes. |
| **Agent Comparison** | Runs two trained policies on the same episode seed and compares their trajectories and summary metrics. This is an illustrative matched replay, not a multi-seed statistical test. |
| **Benchmark Explorer** | Filters the official Stage 07 results by mode, board size, algorithm, and metric; shows five-seed summaries, held-out dynamic-board results, and Holm-adjusted comparisons. |
| **Model Library** | Browses the 180 saved advanced policies and their mode, board size, algorithm, training seed, observation size, action count, SB3 version, file size, and SHA-256 hash. |
| **Project & Reproducibility** | Presents the nine-stage roadmap, runtime settings, research notes, and provenance information. |

### 10.2 Simulator controls

1. Select one of the five environment modes: Deterministic Core, Stochastic Dice, Shield, Dynamic Board, or Competitive vs. Greedy Opponent.
2. Select board size `30`, `50`, or `100`.
3. Set the episode seed. Dynamic mode also accepts a separate dynamic-board seed.
4. Choose Manual, Trained Model, Heuristic Baseline, Random Baseline, or BFS Shortest-Move Planner where available.
5. Start or reset the episode.
6. Use **Step** or **Run to finish** and inspect the board, player/opponent positions, reward, event history, and terminal result.

The 180-policy library contains DQN, PPO, and A2C policies for the four advanced modes. The deterministic core is available for manual and baseline play; there is no deterministic-core policy in this 180-model advanced library.

### 10.3 Inference and model loading
<img width="1391" height="682" alt="Screenshot 2026-12-06 172056" src="https://github.com/user-attachments/assets/8b208135-b95b-41d0-9a37-da446a3d9058" />

- Inference runs on CPU; a GPU is not required for the interactive app.
- Models use Stable-Baselines3 `2.9.2` archive format.
- A selected model is loaded lazily and cached by mode, board size, algorithm, and seed.
- The app checks observation dimensions and discrete action counts before inference.
- The app does not train, overwrite, or modify the historical Stage 01–07 training artifacts.

### 10.4 Application source boundary

The canonical research/training package lives under `src/dicemind/`. The Streamlit release has a separate `src/dicemind_app/` package containing the UI-facing engine adapter, SB3 agent loader, and rendering utilities. The adapter is a separately maintained application implementation of the documented transition contracts; it is not represented as a byte-for-byte replacement of the canonical training package.

The app's Dynamic-mode simulator boards are reproducible demonstrations. Official generalization metrics are read from the Stage 07 held-out evaluation artifacts, not recomputed from those demo boards.

---

## 11. System Architecture

### 11.1 High-level application architecture

```mermaid
flowchart TD
    USER[User] --> UI[Streamlit Application]
    UI --> SIM[Simulator]
    UI --> COMP[Matched Agent Comparison]
    UI --> BEN[Benchmark Explorer]
    UI --> LIB[Model Library]
    UI --> PROJ[Project and Reproducibility]

    SIM --> ENGINE[Game Engine Adapter]
    COMP --> ENGINE
    SIM --> AGENTS[SB3 Agent Loader]
    COMP --> AGENTS
    AGENTS --> POLICIES[180 Saved Policies]
    ENGINE --> CONTRACT[Observation / Action Contract]
    CONTRACT --> AGENTS

    BEN --> RESULTS[Stage 07 Result Tables]
    LIB --> REGISTRY[Model Registry and SHA-256]
    RESULTS --> STATS[Statistical Summaries and Pairwise Tests]
    PROJ --> DOCS[Roadmap, Runtime and Provenance Docs]
```

### 11.2 Runtime layers

| Layer | Components | Responsibility |
|---|---|---|
| Presentation | Streamlit, Plotly | UI controls, board visualization, metrics, tables, filters, comparison plots. |
| Game adapter | `engine.py`, `visuals.py` | Mode-specific transitions, fixed board maps, horizon, resources, dynamic demo boards, opponent behavior, rendering. |
| Policy interface | `agents.py`, Stable-Baselines3 | CPU policy loading, caching, observation/action validation, action inference. |
| Evidence layer | CSV/JSON data, model registry, hashes | Per-run results, held-out outcomes, statistical tests, QA, provenance, model metadata. |

### 11.3 Stage 07 model matrix

```mermaid
flowchart LR
    subgraph Algorithms
      DQN[DQN]
      PPO[PPO]
      A2C[A2C]
    end
    subgraph Modes
      STO[Stochastic]
      SH[Shield]
      DY[Dynamic]
      CO[Competitive]
    end
    subgraph Boards
      B30[30 Squares]
      B50[50 Squares]
      B100[100 Squares]
    end
    subgraph Seeds
      S1[42]
      S2[123]
      S3[2026]
      S4[27182]
      S5[31415]
    end
    DQN --> M[3 × 4 × 3 × 5 = 180 trained policies]
    PPO --> M
    A2C --> M
    STO --> M
    SH --> M
    DY --> M
    CO --> M
    B30 --> M
    B50 --> M
    B100 --> M
    S1 --> M
    S2 --> M
    S3 --> M
    S4 --> M
    S5 --> M
```

---

## 12. Repository Structure

The repository is organized into three layers: the canonical research project, Stage 07's experimental evidence, and the Stage 08–09 application/documentation bundle.

```text
DiceMind/
│
├── artifacts/                              # Canonical experiment outputs
│   ├── stage01/                            # Design QA
│   ├── stage03/                            # Classical RL runs, tables and traces
│   ├── stage04/
│   │   ├── models/                          # 45 fixed-board SB3 policies
│   │   └── ...                              # Runs, checkpoints, QA and summaries
│   ├── stage05/                             # Dynamic boards, contracts and QA
│   ├── stage06/
│   │   ├── models/                          # Reward-ablation DQN policies
│   │   └── ...                              # Reward comparisons and checkpoints
│   └── ...                                  # Board maps and project-level QA
│
├── configs/                                 # Run manifest, project config and oracles
│
├── docs/
│   ├── README_Stage07_Kit.md
│   └── Stage07_Protocol.md
│
├── notebooks/
│   ├── 01_Research_System_Design.ipynb
│   ├── 02_Environment_Engineering.ipynb
│   ├── 03_Classical_RL_Baselines.ipynb
│   ├── 04_Deep_Reinforcement_Learning.ipynb
│   ├── 05_Advanced_Environment_Engineering.ipynb
│   ├── 06_Reward_Engineering.ipynb
│   └── 07_Experimental_Benchmarking.ipynb
│
├── src/dicemind/                            # Canonical research/training source
│   ├── core.py
│   ├── env.py
│   ├── classical.py
│   ├── deep.py
│   ├── advanced.py
│   ├── advanced_env.py
│   ├── advanced_qa.py
│   ├── reward.py
│   ├── reward_tabular.py
│   ├── reward_deep.py
│   ├── render.py
│   ├── stage03_runner.py
│   ├── stage04_runner.py
│   ├── stage05_runner.py
│   ├── stage06_runner.py
│   └── stage07_runner.py
│
├── tests/
│   └── qa.py
│
├── stage07_candidate_review/                # Full Stage 07 audit/evidence package
│   ├── artifacts/                           # Runs, evaluation, statistics, QA, hashes
│   ├── models/                              # 180 trained advanced-mode policies
│   ├── tools/                               # Post-run review/repair tooling
│   ├── candidate_lock.json                  # Immutable run lock metadata
│   └── Stage07_Review_Report.md
│
├── releases/
│   └── stage08_09_release_candidate/
│       ├── app.py                            # Streamlit entry point
│       ├── src/dicemind_app/
│       │   ├── engine.py
│       │   ├── agents.py
│       │   └── visuals.py
│       ├── models/                           # 180 app-loadable policy archives
│       ├── data/                              # Benchmark data and provenance
│       ├── docs/                              # Architecture, guide, QA and report
│       ├── notebooks/08_09_Quickstart.ipynb
│       ├── scripts/                           # Build and validation utilities
│       ├── tests/                             # Application engine tests
│       ├── qa/                                # Machine-readable QA records
│       ├── requirements.txt
│       ├── pyproject.toml
│       └── Dockerfile
│
├── environment_versions.json
├── manifest.json
├── project_status.json
└── requirements.txt
```

### 12.1 Canonical source package

| Module | Responsibility |
|---|---|
| `core.py` | Core board/game logic and shared primitives. |
| `env.py` | Core Gymnasium environment interface. |
| `classical.py` | Classical baselines and tabular learning utilities. |
| `deep.py` | Deep-RL model/training configuration. |
| `advanced.py` | Advanced environment mechanics and supporting logic. |
| `advanced_env.py` | Advanced Gymnasium environment wrapper. |
| `advanced_qa.py` | Advanced environment QA checks. |
| `reward.py` | Shared reward definitions. |
| `reward_tabular.py` | Tabular reward-ablation workflow. |
| `reward_deep.py` | Deep-RL reward-ablation workflow. |
| `render.py` | Board/game rendering utilities. |
| `stage03_runner.py`–`stage07_runner.py` | Stage-specific experiment orchestration. |

### 12.2 Important artifact groups

- `artifacts/stage03/`: baseline runs, final runs, aggregate summaries, Q-tables, policy traces, checkpoints, training episodes, plots, and QA.
- `artifacts/stage04/`: 45 fixed-board SB3 models and their run, evaluation, checkpoint, trace, and QA records.
- `artifacts/stage05/`: dynamic board pool, environment contracts, smoke runs, provenance, and QA.
- `artifacts/stage06/`: Q-tables, 30 new DQN reward-ablation models, paired deltas, runs, checkpoints, training records, and QA.
- `stage07_candidate_review/artifacts/`: advanced training/evaluation records, statistical summaries, pairwise comparisons, dynamic held-out results, policy probes, QA, provenance, and manifests.
- `releases/stage08_09_release_candidate/models/`: app-facing copy of the 180 advanced policies, with `model_registry.json`.

---

## 13. Installation and Quick Start

The interactive application runs on CPU. It does not retrain the historical policies. The following commands are run **from the Stage 08–09 application directory**.

### 13.1 Local setup

Recommended runtime: Python 3.13. The package metadata requires Python 3.10 or newer. The saved model archives record Stable-Baselines3 `2.9.2`.

```bash
cd releases/stage08_09_release_candidate

python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the pinned application dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py --server.port 8501
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### 13.2 Google Colab

The Stage 08–09 bundle includes `notebooks/08_09_Quickstart.ipynb`. Open it in Colab and run its cells in order. The notebook mounts Google Drive, sets the project path, installs the runtime dependencies, executes the available QA/validation steps, launches Streamlit, and exposes the app in a Colab browser window.

For a merged repository layout, the release directory is:

```text
/content/drive/MyDrive/DiceMind/releases/stage08_09_release_candidate
```

The included quickstart was originally configured for a standalone Drive folder named `DiceMind_Final_Release_Candidate`. When using the merged repository path above, update the notebook's `PROJECT` variable to that path before running it.

The essential launch sequence is:

```python
from google.colab import drive, output
from pathlib import Path
import os

drive.mount('/content/drive')
PROJECT = Path('/content/drive/MyDrive/DiceMind/releases/stage08_09_release_candidate')
os.chdir(PROJECT)
```

```python
%pip install -r requirements.txt
```

```bash
!streamlit run app.py --server.port 8501 --server.headless true --server.address 0.0.0.0
```

Then expose port `8501` from Colab:

```python
output.serve_kernel_port_as_window(8501)
```

### 13.3 Docker

A Dockerfile is included in the application directory.

```bash
cd releases/stage08_09_release_candidate

docker build -t dicemind:latest .
docker run --rm -p 8501:8501 dicemind:latest
```

Open `http://localhost:8501`.

### 13.4 Runtime dependencies

The application `requirements.txt` specifies:

| Package | Version constraint |
|---|---|
| NumPy | `2.4.6` |
| Pandas | `2.2.3` |
| Gymnasium | `1.4.0` |
| Stable-Baselines3 | `2.9.2` |
| Streamlit | `>=1.40,<2.0` |
| Plotly | `>=5.24,<7.0` |
| PyTorch | `>=2.3,<3.0` |

The saved policies record Stable-Baselines3 `2.9.2`. Keep that version aligned with the model metadata when loading the archived policies.

---

## 14. Tests, QA, and Artifact Integrity

### 14.1 Stage-level QA record

| Stage | Recorded QA / verification |
|---:|---|
| 01–02 | Design and environment deliverables preserved in the canonical project and their stage notebooks. |
| 03 | 208 passed, 0 failed, 0 skipped. |
| 04 | 251 passed, 0 failed, 0 skipped; 45 SB3 model runs. |
| 05 | 1,431 passed, 0 failed, 0 skipped; 1,050 dynamic boards and 36 smoke runs. |
| 06 | 1,440 passed, 0 failed, 0 skipped; 90 reward-comparison records. |
| 07 | 43 passed, 0 failed, 0 skipped; 180 runs, 180 models, 4,680 checkpoints, 9,216,000 interactions. |
| 08 | 12/12 engine unit tests passed; 180/180 model SHA-256 and ZIP CRC checks passed; 180/180 MLP input/output shape checks passed; 180/180 synthetic forward passes passed; 15/15 archived action probes matched. |
| 09 | Final report and 15-slide presentation generated and reviewed; quickstart, user guide, deployment guide, and QA records included. |

### 14.2 Run the application tests

From `releases/stage08_09_release_candidate/`:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python scripts/validate_release.py
```

The validation script checks the application model bundle and benchmark evidence. The original packaging container did not execute a fresh Stable-Baselines3 `.load()` or live Streamlit session because those runtime packages were unavailable there; the project owner subsequently confirmed the application running successfully in the target runtime. This distinguishes the automated package audit from the later live application check.

The automated checks include:

- SHA-256 and file-size agreement for all 180 model archives.
- ZIP CRC integrity for all 180 model archives.
- Stable-Baselines3 version metadata.
- Policy MLP input/output dimensions against the registry.
- Deterministic synthetic forward execution of the saved policy networks.
- Archived action-probe parity checks.
- Stage 07 run-matrix and interaction-budget reconciliation.
- Presence and row counts of statistical summaries and pairwise comparisons.

### 14.3 Stage 07 evidence summary

| Evidence item | Count |
|---|---:|
| Advanced training runs | 180 |
| Saved advanced models | 180 |
| Environment interactions | 9,216,000 |
| Checkpoints | 4,680 |
| Evaluation episodes | 13,590 |
| Training-episode records | 1,106,226 |
| Statistical-summary rows | 324 |
| Pairwise-comparison rows | 324 |
| Bounded rate-confidence-interval rows | 108 |
| Baseline evaluation episodes | 2,412 |
| Stage 07 QA | 43 PASS / 0 FAIL / 0 SKIP |
| Candidate manifest entries checked in review export | 213 / 213 |

### 14.4 Model naming convention

Stage 07 policy archives follow this pattern:

```text
adv-{mode}-{board_size}-{algorithm}-{seed}.zip
```

Examples:

```text
adv-stochastic-30-dqn-42.zip
adv-shield-50-ppo-123.zip
adv-dynamic-100-a2c-31415.zip
adv-competitive-100-dqn-2026.zip
```

The model registry records the model filename, mode, board size, algorithm, seed, observation dimension, action count, Stable-Baselines3 version, file size, and SHA-256 hash.

---

## 15. Reproducibility and Research Notes

### 15.1 Reproducibility controls

- Fixed experiment matrix and explicit training-seed list.
- Frozen board configurations and an official held-out dynamic-board test split.
- Fixed interaction budget per training run.
- Checkpoint schedule recorded at 2,048-interaction intervals.
- Candidate lock binding input manifest, runner, protocol, and runtime versions.
- Run-level IDs and per-run episode/checkpoint records.
- Saved SB3 models, model hashes, ZIP integrity checks, and a model registry.
- Explicit distinction between training-time checkpoints, evaluation episodes, and independent training seeds.
- Test-set use is reserved for final evaluation, not policy selection or hyperparameter tuning.

### 15.2 Historical Stage 07 source traceability

The Stage 07 review materials preserve the original lock-bound training runner, the candidate lock, and separate post-run analysis scripts. The archived Colab execution history was not available in the review export, so the exact in-memory runner object loaded at every historical training start cannot be reconstructed solely from the archive. This is a **historical provenance limitation**, not a reported gameplay or current application runtime error. The original runner and lock are retained for auditability; the post-run analysis source is kept separate from the training source.

The project status remains **Approved** as recorded in this README. The provenance note is retained so readers can distinguish approval status from the narrower question of reconstructing every detail of an old interactive runtime session.

### 15.3 Environment/application source boundary

The original research and training implementation is in `src/dicemind/`. The Streamlit app has a separate UI-facing implementation in `releases/stage08_09_release_candidate/src/dicemind_app/`. This split isolates application inference and visualization from the historical experiment runners. The app's own Dynamic-mode examples are not the official Stage 05 held-out test pool; official Dynamic benchmark metrics are loaded from the preserved Stage 07 result artifacts.

### 15.4 Statistical interpretation

- The five independently trained model seeds are the independent units for algorithm comparisons.
- Episodes, checkpoints, and test boards are nested observations and must not be counted as extra independent training runs.
- No Stage 07 advanced-mode pairwise comparison passed Holm correction.
- A model winning one matched simulator episode is not evidence of statistical superiority.
- Reported success percentages are descriptive means over the documented evaluation design.
- Reward-ablation conclusions use the original reward scale for final comparisons.

---

## 16. Documentation and Deliverables

| File / folder | Description |
|---|---|
| `notebooks/01_Research_System_Design.ipynb` | Research definition and system design. |
| `notebooks/02_Environment_Engineering.ipynb` | Core environment implementation. |
| `notebooks/03_Classical_RL_Baselines.ipynb` | Classical baselines and tabular RL. |
| `notebooks/04_Deep_Reinforcement_Learning.ipynb` | DQN, PPO, and A2C training. |
| `notebooks/05_Advanced_Environment_Engineering.ipynb` | Advanced environment modes and dynamic board engineering. |
| `notebooks/06_Reward_Engineering.ipynb` | Original, minimum-moves, and PBRS comparison. |
| `notebooks/07_Experimental_Benchmarking.ipynb` | Stage 07 experiment execution and benchmarking workflow. |
| `releases/stage08_09_release_candidate/notebooks/08_09_Quickstart.ipynb` | Colab quickstart, validation, and UI launch. |
| `docs/Stage07_Protocol.md` | Stage 07 training/evaluation protocol and statistical design. |
| `stage07_candidate_review/Stage07_Review_Report.md` | Stage 07 post-run review and artifact summary. |
| `releases/stage08_09_release_candidate/docs/ARCHITECTURE.md` | UI and runtime architecture. |
| `releases/stage08_09_release_candidate/docs/USER_GUIDE.md` | Simulator and dashboard user instructions. |
| `releases/stage08_09_release_candidate/docs/DEPLOYMENT_GUIDE.md` | Local, Colab, and Docker deployment. |
| `releases/stage08_09_release_candidate/docs/PROVENANCE_AND_LIMITATIONS.md` | Reproducibility boundaries and audit notes. |
| `releases/stage08_09_release_candidate/DiceMind_Final_Project_Report.docx` | Formatted final project report. |
| `releases/stage08_09_release_candidate/DiceMind_Final_Presentation.pptx` | 15-slide project presentation. |

---

## 17. Troubleshooting

| Symptom | Resolution |
|---|---|
| Streamlit port `8501` is already in use | Start on another port, for example `--server.port 8502`, and expose the same port from Colab. |
| First model load is slower than later loads | This is expected for the first lazy load. Later requests reuse the cached selected policy. |
| Model does not match the selected environment | Confirm the selected mode and board size. The app checks observation and action dimensions before inference. |
| Colab opens a blank or inaccessible page | Launch Streamlit with `--server.address 0.0.0.0 --server.headless true`, then open it through `output.serve_kernel_port_as_window(PORT)`. |
| Quickstart cannot find `app.py` | Set the notebook's `PROJECT` variable to the actual `stage08_09_release_candidate` directory. |
| Benchmark Explorer and simulator Dynamic results differ | Benchmark Explorer shows the official held-out Stage 07 results; the simulator generates separate demonstration boards. They are intentionally different datasets. |
| Agent Comparison differs from benchmark rankings | Agent Comparison is a single matched episode. Use Benchmark Explorer for the five-seed statistical results. |

---

<div align="center">

**DiceMind — From a formal MDP to trained agents, statistical evidence, and an interactive RL laboratory.**

*Stages 01–09 · Completed and Approved · 2026*

</div>
