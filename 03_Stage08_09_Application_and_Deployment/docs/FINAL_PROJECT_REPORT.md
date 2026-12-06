# DiceMind: Smart Dice Board Game Using Reinforcement Learning

## Abstract

DiceMind is a reinforcement-learning project built around a configurable Snakes & Ladders-style game. The project develops and compares classical reinforcement-learning baselines and deep reinforcement-learning algorithms across deterministic and extended game settings. The documented roadmap covers environment design, tabular learning, DQN/PPO/A2C, stochastic and shield mechanics, dynamic boards, reward engineering, experimental benchmarking, an interactive application, and final documentation/deployment.

The available Stage 07 candidate records 180 advanced-mode training runs, 9,216,000 environment interactions, 4,680 checkpoints, 13,590 evaluation episodes, and 43 passing QA checks. The Stage 08–09 release candidate bundles the saved models, benchmark records, a Streamlit-based simulator/benchmark explorer, unit tests, deployment instructions, and this report. A standalone Stage 08 game-engine adapter is used because the Stage 07 review archive did not include the original canonical environment source package. Stage 07 remains a candidate pending independent review due to an unresolved historical training-source provenance limitation.

## 1. Problem and Objectives

The task is to construct an RL environment in which an agent selects die outcomes to reach a terminal board square while responding to ladders, snakes, limited-use resources, changing boards, and an opposing policy. The project studies both task performance and learning behavior.

Objectives:

1. Define a reproducible MDP and board transition system.
2. Establish transparent random, heuristic, graph-search, and value-iteration references.
3. Implement tabular Q-Learning and SARSA.
4. Train DQN, PPO, and A2C under controlled interaction budgets.
5. Extend the environment with stochastic dice, shield resources, dynamic boards, and a fixed competitive opponent.
6. Compare original and shaped reward schemes without changing the original-reward evaluation scale.
7. Evaluate advanced modes across independent model seeds and held-out dynamic boards.
8. Deliver an interactive simulator and a reproducible documentation/deployment bundle.

## 2. Game and MDP Formulation

The board contains positions 1 through N. The player starts at position 1 and the goal is position N. The core deterministic action is a die choice from 1 through 6. The discount factor is γ = 0.97. The external episode horizon is 2N decisions. The goal is a true terminal state; timeout is a truncation/episode limit.

### Core reward and transition rules

| Event | Next state | Reward |
|---|---|---:|
| Normal landing | Landing square | -1 |
| Ladder landing | Ladder destination (one jump only) | +20 |
| Snake landing | Snake destination (one jump only) | -20 |
| Overshoot beyond N | Remain in current state | -10 |
| Reach goal N | Terminal goal | +100 |

Goal reward overrides ordinary landing event reward. Chained jumps are not applied in one action. The deterministic core observation is an N-dimensional float32 one-hot vector of the player's position.

### Fixed reference boards

| N | Snakes | Ladders | BFS minimum moves | Finite-horizon DP return |
|---:|---|---|---:|---:|
| 30 | 14→5, 22→11, 28→17 | 3→12, 8→19, 16→25 | 3 | 133.4900 |
| 50 | 14→5, 23→10, 34→21, 42→29, 48→37 | 3→12, 8→20, 17→30, 27→39, 36→46 | 4 | 149.4853 |
| 100 | 17→6, 29→13, 38→22, 49→32, 61→44, 74→53, 87→66, 97→79 | 3→15, 9→26, 19→35, 31→47, 43→59, 55→72, 68→84, 81→94 | 8 | 150.610174 |

BFS is a shortest-move reference. It is not interchangeable with the discounted-return-optimal finite-horizon dynamic-programming reference.

## 3. Algorithms and Baselines

### Classical references

- Random policy.
- One-step heuristic policy.
- BFS shortest-move planner.
- Stationary Value Iteration and finite-horizon dynamic programming as planning references.

### Tabular learning

- Q-Learning.
- SARSA.

The Stage 03 benchmark used two tabular algorithms × three board sizes × five independent seeds = 30 runs, each with 51,200 interactions.

### Deep reinforcement learning

- Deep Q-Network (DQN).
- Proximal Policy Optimization (PPO).
- Advantage Actor-Critic (A2C).

The Stage 04 benchmark used three deep algorithms × three board sizes × five seeds = 45 runs, each with 51,200 interactions. The included Stage 07 policy library contains DQN, PPO, and A2C for the four advanced environment modes.

## 4. Advanced Environment Modes

### Stochastic dice

A die value is sampled and shown to the agent. The action is to accept the observed die or use one reroll token. The reroll is immediate, and only one reroll is available per episode. A depleted reroll request receives the specified invalid-resource penalty.

### Shield mode

The action space contains the six ordinary die actions and six die-plus-shield-request actions. The shield token is consumed whenever requested, even if no snake is hit or if the move overshoots. A shielded snake landing leaves the player on the snake head with the normal-step reward. A request after depletion receives the invalid-resource penalty.

### Dynamic boards

A board is sampled and held fixed for an episode. The documented project split contains, per size, 200 training boards, 50 validation boards, and 100 held-out test boards. The original Stage 05 board file is not present in the Stage 07 review archive. The official Stage 07 held-out results remain available in the supplied benchmark CSV. The Stage 08 app generates separate reproducible demo boards and does not substitute them for the official held-out set.

### Competitive mode

The learning agent moves first, followed by a fixed deterministic greedy opponent. The opponent's tie-break order is immediate reward, progress, then smaller die. Player success has priority. If the opponent reaches the goal, the player's turn reward is replaced with -100 and the episode ends as a loss. This is a single-agent policy against a fixed opponent, not multi-agent reinforcement learning.

## 5. Reward Engineering (Stage 06)

Three reward schemes were studied:

1. Original reward.
2. Minimum-moves reward: -1 per decision, including the goal transition.
3. Potential-Based Reward Shaping (PBRS):

\[
R'(s,a,s') = R(s,a,s') + \gamma\Phi(s') - \Phi(s),\qquad
\Phi(s)=-20\frac{N-s}{N-1}.
\]

The goal potential is zero. Timeout handling and truncation semantics were kept explicit; the report does not claim finite-horizon policy invariance without a terminal correction. The ablation focused on Q-Learning and DQN, across three board sizes and five paired seeds. Thirty original-reward control runs were reused, and sixty new runs covered the two alternative reward schemes. This produced 90 comparison records and 3,072,000 new interactions. All final policies in the comparison achieved success and the BFS-minimum move count under the reported final outcome. Minimum-moves reward accelerated DQN convergence on all tested boards but slowed Q-Learning; PBRS effects were not consistent. The comparisons did not establish a statistically significant adjusted difference (minimum Holm-adjusted p-value 0.75).

## 6. Experimental Protocol (Stage 07)

The advanced benchmark matrix contains:

- 4 modes × 3 board sizes × 3 algorithms × 5 independent training seeds = 180 runs.
- 51,200 interactions per run = 9,216,000 interactions.
- CPU training, one environment per run, and checkpoint interval 2,048.
- Primary statistical unit: independently trained model seed.
- The Stage 07 protocol records held-out test use and states that test data was not used for policy/model selection.

Artifacts include raw per-run results, checkpoint records, held-out dynamic board summaries, statistical summaries, pairwise comparisons with Holm correction, model files, model hashes, QA, and provenance information.

## 7. Results

### 7.1 Core benchmark

All algorithms achieved a 100% final success mean on each fixed board in the 15 per-algorithm/per-board summaries. DQN, Q-Learning, and SARSA matched BFS minimum move counts on all three boards. PPO and A2C generally used more moves on the smaller and medium boards. DQN's mean discounted return matched the finite-horizon DP reference on all three fixed boards.

| N | Algorithm | Success mean | Mean moves | Mean discounted return | Converged fraction |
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

### 7.2 Advanced modes — mean across five trained seeds

Success rate by mode, board, and algorithm:

| Mode | N | DQN | PPO | A2C |
|---|---:|---:|---:|---:|
| Stochastic | 30 | 93.6% | 100.0% | 100.0% |
| Stochastic | 50 | 98.4% | 100.0% | 100.0% |
| Stochastic | 100 | 100.0% | 100.0% | 100.0% |
| Shield | 30 | 100.0% | 100.0% | 100.0% |
| Shield | 50 | 100.0% | 100.0% | 100.0% |
| Shield | 100 | 100.0% | 100.0% | 100.0% |
| Dynamic held-out | 30 | 96.8% | 97.0% | 92.2% |
| Dynamic held-out | 50 | 91.8% | 85.4% | 73.6% |
| Dynamic held-out | 100 | 79.6% | 42.0% | 48.4% |
| Competitive | 30 | 100.0% | 80.0% | 100.0% |
| Competitive | 50 | 100.0% | 80.0% | 100.0% |
| Competitive | 100 | 100.0% | 60.0% | 0.0% |

For Dynamic mode, the table uses the 100-board held-out test split per size, not the app's generated demo boards. DQN retained the strongest descriptive success mean on the largest held-out board size. PPO led slightly on the 30-square held-out set. These descriptive means should not be overstated as universal algorithm rankings.

### 7.3 Statistical inference

The advanced-mode pairwise table contains 324 comparisons. No comparison passed Holm correction; the minimum adjusted p-value was 0.2857. The reward ablation also had no adjusted comparison below 0.05; its minimum Holm-adjusted p-value was 0.75. Five independent seeds per comparison cell limit statistical power. Episodes/checkpoints are nested within each trained model and are not additional independent training seeds.

## 8. Stage 08 — Interactive Application

The Streamlit application provides:

- Interactive board simulator with step-by-step play and automated rollout.
- Manual, random, one-step heuristic, and BFS shortest-move controls where appropriate.
- CPU loading of DQN/PPO/A2C saved policies for the four advanced modes.
- Observation/action-space compatibility checks before inference.
- Matched two-agent episode replay with trajectories.
- Benchmark explorer for per-seed advanced results, held-out dynamic results, and Holm-adjusted tests.
- Model registry with the 180 filenames, seeds, dimensions, SB3 version, sizes, and SHA-256 hashes.

The Stage 08 game engine is a standalone adapter reconstructed from the written environment contract because the review archive omitted the canonical environment source package. It is not labelled as the original source. The dynamic boards shown in the simulator are application demos, not official Stage 05 test boards.

## 9. Stage 09 — Documentation and Deployment

The release includes this project report, a user guide, a deployment guide, an architecture diagram, provenance and limitations notes, a Colab quickstart notebook, dependency file, model registry, unit tests, release-validation script, and a project presentation.

## 10. Quality Assurance Summary

### Stage 07 candidate evidence

- Candidate Manifest: 213/213 file entries checked in the supplied review export.
- Saved model hashes: 180/180.
- Model archive ZIP CRC checks: 180/180.
- Checkpoints: 4,680.
- Evaluation episodes: 13,590.
- Stage 07 QA: 43 PASS, 0 FAIL, 0 SKIP.

### Stage 08 local build checks

- 12/12 game-engine unit tests passed.
- All 180 model archives passed size/hash/ZIP checks.
- All 180 saved policy state dictionaries passed input/output layer-shape checks and deterministic synthetic MLP forward execution.
- 15/15 recorded action predictions matched across Stochastic, Shield, and Competitive probe examples reconstructed from saved traces.
- Python compilation passed for the app and adapter modules.
- The packaging environment did not have Streamlit, Gymnasium, or Stable-Baselines3 installed and had no network access. A fresh `Stable-Baselines3 .load()` and Streamlit UI launch are therefore target-runtime acceptance checks, not claims already completed in this build environment.

## 11. Limitations and Reproducibility Risks

1. Stage 07 remains a candidate pending independent approval because the historical Colab runtime history was unavailable and the exact training-time loaded Runner cannot be established conclusively.
2. The corrected Stage 07 post-run analysis source is separate from the original lock-bound training source. The Candidate Lock and archived original source are preserved; no post-run fix changes the trained weights.
3. The canonical original environment package and official Stage 05 dynamic-board file were not included in the supplied review archive. The app uses a documented-contract adapter and clearly labelled dynamic demo boards.
4. The build container did not have the runtime packages needed to launch Streamlit or perform a full Stable-Baselines3 model deserialization. Install the requirements and run the deployment checklist in Colab or locally.
5. Model-vs-model playback in the app uses one matched episode and is illustrative only. Statistical conclusions must come from the multi-seed benchmark records.

## 12. Conclusion

DiceMind demonstrates an end-to-end RL workflow: a formalized board-game MDP, tabular and deep RL agents, reward ablation, advanced environment mechanics, multi-seed benchmarking, held-out dynamic-board evaluation, statistical correction, and a new interactive application/documentation bundle. The recorded evidence shows strong fixed-board performance by Q-Learning, SARSA, and DQN, robust shield-mode success, and differing generalization behavior on held-out dynamic boards. Competitive results favor DQN and A2C on smaller/medium boards, while A2C degrades on the largest board. However, the five-seed design and lack of Holm-significant advanced comparisons require cautious interpretation.

The Stage 08–09 deliverable is packaged as a Release Candidate. The remaining deployment acceptance step is to install the pinned dependencies in the target runtime, load a saved model through Stable-Baselines3, launch the Streamlit interface, and complete the short smoke checklist. Stage 07's historical source-provenance limitation remains explicitly documented rather than hidden.
