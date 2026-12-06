# DiceMind

## Approved stages
- Stage 01: Research & System Design
- Stage 02: Environment Engineering

## Validation
Stage 02 passed 2,191 tests.
No failures or skipped tests.

## Next stage
Stage 07: Planning pending

## Execution
Run experiments in a temporary Colab workspace.
Publish only approved artifacts to Google Drive.

The authoritative Stage 02 QA results are stored
in artifacts/qa_summary.json and qa_results.csv.

## Stage 03: Classical RL & Baselines (approved)
208 QA checks passed; 30 final runs and 12 smoke pilots. All 30 saved greedy policies independently replayed. Q-Learning matched BFS and finite-horizon DP on all three fixed boards. SARSA used nine moves on the 100-square board versus eight for Q-Learning. The convergence metric is the first qualifying three-checkpoint window, not a proof of asymptotic convergence. These results do not establish generalization.
The original training notebook is retained unchanged for reproducibility; it expects the Stage 02 input manifest. The candidate provenance is retained unchanged as historical evidence; approval is recorded in project_status.json.


## Stage 04 — Deep Reinforcement Learning

Status: APPROVED

- 251 QA checks passed; 45 final and 18 pilot runs.
- 45 neural policies independently replayed from saved weights.
- All 45 final greedy policies reached the goal on the fixed boards.
- DQN matched BFS and the optimal discounted return on all boards and seeds.
- Operational convergence: DQN 15/15, PPO 9/15, A2C 6/15.
- Results are fixed-board results, not evidence of generalization.



## Stage 06 — Reward Engineering

Status: APPROVED

- 1,440 QA checks passed; 0 failed and 0 skipped.
- 90 fixed-board comparison runs: 30 approved original-reward controls and 60 new runs.
- Q-Learning and DQN were compared across 30-, 50-, and 100-square boards, five seeds, and Original, Minimum-Moves, and Potential-Based reward schemes.
- 3,072,000 new training interactions, 2,340 checkpoints, 450,481 completed new episodes, 30 saved DQN models, and 30 Q-tables.
- PBRS validation confirmed the value shift and preservation of optimal action sets on all three boards; terminal potential is zero.
- All 90 final policies reached the BFS-minimum move count and the original-reward oracle. All 60 paired final-outcome deltas were zero.
- Reward schemes changed convergence speed, not final fixed-board performance. Minimum-Moves accelerated DQN convergence on all three boards, but slowed Q-Learning; PBRS did not consistently accelerate convergence.
- These are fixed-board ablation results, not evidence of generalization to unseen boards.

## Current next stage
Stage 07: Planning pending


## Stage 05 — Advanced Environment Engineering

Status: APPROVED

- 1,431 QA checks passed; 1,323 independently repeated engine checks.
- 1,050 distinct reproducible boards (600 train, 150 validation, 300 test).
- 24 official environment checks and 36 smoke runs (36,864 interactions).
- Smoke outcomes: 14 successes, 8 losses, 14 timeouts. These are integration diagnostics, not benchmark scores.
- Competitive mode is single-agent RL against a fixed opponent.
- No smoke models or temporary archives are published.
