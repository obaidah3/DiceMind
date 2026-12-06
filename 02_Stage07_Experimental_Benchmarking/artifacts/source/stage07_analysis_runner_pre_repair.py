
from __future__ import annotations

import os, json, gzip, hashlib, itertools, math, platform, time, zipfile
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import gymnasium as gym
import torch
from gymnasium.utils.env_checker import check_env as gym_check
from stable_baselines3.common.env_checker import check_env as sb3_check
from stable_baselines3.common.callbacks import BaseCallback

from dicemind.core import Board, Rules, load_config
from dicemind.advanced import MODES, fingerprint, distances
from dicemind.advanced_env import AdvancedDiceEnv
from dicemind.classical import planners
from dicemind.deep import make_model, CLASSES, HP


STAGE07_PROTOCOL = {
    "stage": 7,
    "title": "Experimental Benchmarking",
    "status": "CANDIDATE_NOT_APPROVED",
    "core_retraining": False,
    "reuse": {
        "stage03_fixed_runs": 30,
        "stage04_fixed_runs": 45,
        "stage06_comparison_records": 90,
    },
    "advanced_modes": ["stochastic", "shield", "dynamic", "competitive"],
    "algorithms": ["DQN", "PPO", "A2C"],
    "boards": [30, 50, 100],
    "training_seeds": [42, 123, 2026, 31415, 27182],
    "interactions_per_run": 51200,
    "checkpoint_interval": 2048,
    "expected_advanced_runs": 180,
    "expected_advanced_interactions": 9216000,
    "dynamic_evaluation": {
        "train_diagnostic_boards_per_size": 50,
        "validation_boards_per_size": 50,
        "test_boards_per_size": 100,
        "test_is_held_out": True,
    },
    "stochastic_evaluation_episodes_per_run": 100,
    "deterministic_evaluation_episodes_per_run": 1,
    "training_device": "cpu",
    "n_envs": 1,
    "checkpoint_probe": "one fixed validation probe per checkpoint; diagnostic only",
    "primary_statistical_unit": "independently trained model seed",
    "competitive_interpretation": "single-agent policy against the fixed deterministic opponent; not MARL",
    "test_policy_selection": "no test-set model selection or hyperparameter tuning",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_safe(value):
    """Convert NumPy scalars and non-finite metrics to standards-compliant JSON values."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def json_write(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_json_safe(obj), indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def json_gz_write(path: Path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload = json.dumps(_json_safe(obj), separators=(",", ":"), allow_nan=False).encode("utf-8")
    with gzip.open(tmp, "wb", compresslevel=6) as f:
        f.write(payload)
    tmp.replace(path)


def json_gz_read(path: Path):
    with gzip.open(path, "rb") as f:
        return json.loads(f.read().decode("utf-8"))


def canonical_board_record(record):
    return (
        int(record["board"]),
        tuple(sorted((int(k), int(v)) for k, v in record["snakes"].items())),
        tuple(sorted((int(k), int(v)) for k, v in record["ladders"].items())),
    )


def load_saved_dynamic_pools(project_root: Path, base_boards):
    raw = json.loads((project_root / "artifacts/stage05/dynamic_boards.json").read_text("utf-8"))
    pools = {n: {"train": [], "validation": [], "test": []} for n in base_boards}
    records = {n: {"train": [], "validation": [], "test": []} for n in base_boards}
    for row in raw:
        n = int(row["board"])
        board = Board(
            n,
            {int(k): int(v) for k, v in row["snakes"].items()},
            {int(k): int(v) for k, v in row["ladders"].items()},
        )
        pools[n][row["split"]].append(board)
        records[n][row["split"]].append(dict(row))
    return pools, records, raw


def audit_project(project_root: Path):
    root = Path(project_root)
    required = [
        "manifest.json", "project_status.json", "configs/project_config.json",
        "artifacts/stage03/final_runs.csv", "artifacts/stage04/final_runs.csv",
        "artifacts/stage05/dynamic_boards.json", "artifacts/stage06/final_runs.csv",
    ]
    for name in required:
        if not (root / name).is_file():
            raise FileNotFoundError(f"Required project file is missing: {name}")

    manifest = json.loads((root / "manifest.json").read_text("utf-8"))
    if not isinstance(manifest, list) or len(manifest) != 160:
        raise AssertionError(f"Expected the frozen 160-file input manifest, got {len(manifest)}")
    manifest_failures = []
    manifest_paths = set()
    for rec in manifest:
        rel = rec["path"]
        manifest_paths.add(rel)
        f = root / rel
        if not f.is_file():
            manifest_failures.append((rel, "missing"))
            continue
        if f.stat().st_size != int(rec["size_bytes"]):
            manifest_failures.append((rel, "size"))
            continue
        if sha256_file(f) != rec["sha256"]:
            manifest_failures.append((rel, "sha256"))
    if manifest_failures:
        raise AssertionError(f"Input manifest integrity failure: {manifest_failures[:10]}")

    status = json.loads((root / "project_status.json").read_text("utf-8"))
    if int(status.get("last_approved_stage", -1)) != 6:
        raise AssertionError("Source project does not identify Stage 06 as the last approved stage.")
    for stage in ["01", "02", "03", "04", "05", "06"]:
        if status.get("stages", {}).get(stage, {}).get("status") != "APPROVED":
            raise AssertionError(f"Stage {stage} is not recorded as APPROVED.")

    cfg, base_boards = load_config(root / "configs/project_config.json")
    if cfg["training_interactions"] != 51200 or cfg["checkpoint_interval"] != 2048:
        raise AssertionError("The approved fixed training budget/checkpoint interval changed.")
    if cfg["training_seeds"] != [42, 123, 2026, 31415, 27182]:
        raise AssertionError("The approved final training seed set changed.")
    if cfg["n_envs"] != 1:
        raise AssertionError("Stage 07 expects the approved single-environment training setup.")

    stage03 = pd.read_csv(root / "artifacts/stage03/final_runs.csv")
    stage04 = pd.read_csv(root / "artifacts/stage04/final_runs.csv")
    stage05_smoke = pd.read_csv(root / "artifacts/stage05/smoke_runs.csv")
    stage06 = pd.read_csv(root / "artifacts/stage06/final_runs.csv")
    stage05_qa = json.loads((root / "artifacts/stage05/qa_summary.json").read_text("utf-8"))
    stage06_qa = json.loads((root / "artifacts/stage06/qa_summary.json").read_text("utf-8"))

    if len(stage03) != 30 or stage03.run_id.nunique() != 30:
        raise AssertionError("Stage 03 fixed-board run matrix is incomplete.")
    if len(stage04) != 45 or stage04.run_id.nunique() != 45:
        raise AssertionError("Stage 04 fixed-board run matrix is incomplete.")
    if len(stage06) != 90 or stage06.run_id.nunique() != 90:
        raise AssertionError("Stage 06 reward comparison matrix is incomplete.")
    if len(stage05_smoke) != 36 or int(stage05_smoke.interactions.sum()) != 36864:
        raise AssertionError("Stage 05 smoke matrix does not match the approved 36 x 1,024 design.")
    if int(stage05_qa["PASS"]) != 1431 or int(stage05_qa["FAIL"]) != 0 or int(stage05_qa["SKIP"]) != 0:
        raise AssertionError("Stage 05 QA summary is not the approved PASS 1431 / FAIL 0 / SKIP 0.")
    if int(stage06_qa["PASS"]) != 1440 or int(stage06_qa["FAIL"]) != 0 or int(stage06_qa["SKIP"]) != 0:
        raise AssertionError("Stage 06 QA summary is not the approved PASS 1440 / FAIL 0 / SKIP 0.")

    pools, records, raw_dynamic = load_saved_dynamic_pools(root, base_boards)
    expected = cfg["dynamic_board_counts"]
    dynamic_checks = []
    for n in base_boards:
        counts = {split: len(pools[n][split]) for split in ("train", "validation", "test")}
        if counts != expected:
            raise AssertionError(f"Dynamic split counts mismatch for N={n}: {counts}")
        keys = [fingerprint(b) for split in ("train", "validation", "test") for b in pools[n][split]]
        if len(keys) != len(set(keys)):
            raise AssertionError(f"Dynamic board split overlap detected for N={n}.")
        if fingerprint(base_boards[n]) in set(keys):
            raise AssertionError(f"Original fixed board leaked into dynamic split for N={n}.")
        reachability_failures = []
        for split in ("train", "validation", "test"):
            for board in pools[n][split]:
                if len(distances(board, cfg["rewards"])) != n:
                    reachability_failures.append(fingerprint(board))
        if reachability_failures:
            raise AssertionError(f"Unreachable states in dynamic split for N={n}: {len(reachability_failures)}")
        dynamic_checks.append({
            "board": n, **counts, "unique": len(set(keys)),
            "all_states_reach_goal": True,
        })

    fixed = pd.concat(
        [stage03.assign(stage=3), stage04.assign(stage=4)],
        ignore_index=True
    )
    expected_algos = {
        30: {"Q-Learning", "SARSA", "DQN", "PPO", "A2C"},
        50: {"Q-Learning", "SARSA", "DQN", "PPO", "A2C"},
        100: {"Q-Learning", "SARSA", "DQN", "PPO", "A2C"},
    }
    for n in base_boards:
        rows = fixed[fixed.board == n]
        if set(rows.algorithm) != expected_algos[n] or not all(
            rows[rows.algorithm == a].seed.nunique() == 5 for a in expected_algos[n]
        ):
            raise AssertionError(f"Fixed benchmark coverage incomplete for N={n}.")

    summary = {
        "input_manifest_entries": len(manifest),
        "input_manifest_sha256": sha256_file(root / "manifest.json"),
        "input_manifest_hash_failures": 0,
        "last_approved_stage": 6,
        "stage03_runs_reused": len(stage03),
        "stage04_runs_reused": len(stage04),
        "stage05_smoke_runs_not_used_as_final_results": len(stage05_smoke),
        "stage06_comparison_records_reused": len(stage06),
        "stage05_qa": stage05_qa,
        "stage06_qa": stage06_qa,
        "dynamic_split_checks": dynamic_checks,
        "readme_note": "README.md has an older stage summary; project_status.json and canonical manifests are authoritative.",
    }
    return {
        "root": root,
        "config": cfg,
        "boards": base_boards,
        "dynamic_pools": pools,
        "dynamic_records": records,
        "raw_dynamic": raw_dynamic,
        "summary": summary,
        "stage03": stage03,
        "stage04": stage04,
        "stage05_smoke": stage05_smoke,
        "stage06": stage06,
        "fixed": fixed,
    }


def make_env_factory(board, rewards, horizon, mode, pool=None):
    def factory():
        return AdvancedDiceEnv(board, rewards, horizon, mode, pool=pool)
    return factory


def run_episode(factory, policy, gamma, seed, mode, trace=False):
    env = factory()
    obs, info = env.reset(seed=int(seed))
    rng = np.random.default_rng(int(seed) + 99173)
    total_reward = 0.0
    discounted_return = 0.0
    moves = 0
    resource_uses = 0
    invalid_resource_requests = 0
    snake_visits = 0
    ladder_visits = 0
    shield_blocks = 0
    opponent_wins = 0
    trace_rows = []
    last = info

    while True:
        action = int(policy(obs, info, rng))
        previous_resource = int(info.get("resource", 0))
        previous_position = int(info.get("position", 1))
        obs, reward, terminated, truncated, info = env.step(action)
        reward = float(reward)
        if previous_resource > 0 and int(info.get("resource", 0)) == 0 and mode in ("stochastic", "shield"):
            resource_uses += 1
        event = str(info.get("event", "unknown"))
        if event == "invalid_resource":
            invalid_resource_requests += 1
        if event == "snake":
            snake_visits += 1
        if event == "ladder":
            ladder_visits += 1
        if event == "shielded":
            shield_blocks += 1
        if event == "opponent_win":
            opponent_wins += 1

        if trace:
            trace_rows.append({
                "move": moves + 1,
                "position_before": previous_position,
                "action": action,
                "observed_die": last.get("observed_die"),
                "die_used": info.get("die"),
                "target": info.get("target"),
                "position_after": int(info.get("position", 1)),
                "opponent_after": int(info.get("opponent", 1)),
                "reward": reward,
                "event": event,
                "resource_after": int(info.get("resource", 0)),
            })

        total_reward += reward
        discounted_return += (float(gamma) ** moves) * reward
        moves += 1
        last = info
        if terminated or truncated:
            break

    result = {
        "success": int(bool(info.get("success", terminated and not info.get("loss", False)))),
        "loss": int(bool(info.get("loss", False))),
        "timeout": int(bool(truncated)),
        "moves": int(moves),
        "reward": float(total_reward),
        "discounted_return": float(discounted_return),
        "resource_uses": int(resource_uses),
        "invalid_resource_requests": int(invalid_resource_requests),
        "snake_visits": int(snake_visits),
        "ladder_visits": int(ladder_visits),
        "shield_blocks": int(shield_blocks),
        "opponent_wins": int(opponent_wins),
    }
    if trace:
        result["trace"] = trace_rows
    if hasattr(env, "close"):
        env.close()
    return result


class AdvancedTrainingLog(gym.Wrapper):
    def __init__(self, env, gamma, mode):
        super().__init__(env)
        self.gamma = float(gamma)
        self.mode = mode
        self.interactions = 0
        self.episodes = []
        self.moves = 0
        self.reward_sum = 0.0
        self.discounted_sum = 0.0
        self.resource_uses = 0
        self.invalid_resource_requests = 0
        self.last_info = {}

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.moves = 0
        self.reward_sum = 0.0
        self.discounted_sum = 0.0
        self.resource_uses = 0
        self.invalid_resource_requests = 0
        self.last_info = info
        return obs, info

    def step(self, action):
        before_resource = int(self.last_info.get("resource", 0))
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward = float(reward)
        self.interactions += 1
        if before_resource > 0 and int(info.get("resource", 0)) == 0 and self.mode in ("stochastic", "shield"):
            self.resource_uses += 1
        if info.get("event") == "invalid_resource":
            self.invalid_resource_requests += 1
        self.reward_sum += reward
        self.discounted_sum += (self.gamma ** self.moves) * reward
        self.moves += 1
        self.last_info = info

        if terminated or truncated:
            self.episodes.append({
                "episode": len(self.episodes) + 1,
                "interactions": int(self.interactions),
                "moves": int(self.moves),
                "reward": float(self.reward_sum),
                "discounted_return": float(self.discounted_sum),
                "success": int(bool(info.get("success", terminated and not info.get("loss", False)))),
                "loss": int(bool(info.get("loss", False))),
                "timeout": int(bool(truncated)),
                "resource_uses": int(self.resource_uses),
                "invalid_resource_requests": int(self.invalid_resource_requests),
            })
        return obs, reward, terminated, truncated, info


class AdvancedCheckpointCallback(BaseCallback):
    def __init__(self, factory, gamma, mode, interval, seed, run_id, log):
        super().__init__(verbose=0)
        self.factory = factory
        self.gamma = float(gamma)
        self.mode = mode
        self.interval = int(interval)
        self.seed = int(seed)
        self.run_id = run_id
        self.log = log
        self.rows = []
        self.eval_seconds = 0.0

    def record(self, interactions):
        interactions = int(interactions)
        if self.rows and self.rows[-1]["interactions"] == interactions:
            return
        started = time.perf_counter()
        result = run_episode(
            self.factory,
            lambda obs, info, rng: int(np.asarray(self.model.predict(obs, deterministic=True)[0]).reshape(-1)[0]),
            self.gamma,
            self.seed,
            self.mode,
            trace=False,
        )
        self.eval_seconds += time.perf_counter() - started
        self.rows.append({
            "run_id": self.run_id,
            "interactions": interactions,
            "completed_training_episodes": len(self.log.episodes),
            **result,
        })

    def _on_training_start(self):
        self.record(0)

    def _on_rollout_start(self):
        t = int(self.num_timesteps)
        if t > 0 and t % self.interval == 0:
            self.record(t)

    def _on_step(self):
        return True


def solve_stochastic_dp(board, rewards, gamma, horizon):
    n = board.n
    rules = Rules(board, rewards)
    values = np.zeros((horizon + 1, n + 1, 7, 2), dtype=np.float64)
    policy = np.zeros((horizon + 1, n + 1, 7, 2), dtype=np.int8)

    for t in range(1, horizon + 1):
        for pos in range(1, n):
            for die in range(1, 7):
                for resource in (0, 1):
                    tr = rules.transition(pos, die - 1)
                    future = 0.0 if tr.terminated or t == 1 else gamma * values[t - 1, tr.position, 1:7, resource].mean()
                    q_accept = tr.reward + future

                    if resource:
                        reroll_values = []
                        for reroll_die in range(1, 7):
                            rt = rules.transition(pos, reroll_die - 1)
                            rf = 0.0 if rt.terminated or t == 1 else gamma * values[t - 1, rt.position, 1:7, 0].mean()
                            reroll_values.append(rt.reward + rf)
                        q_reroll = float(np.mean(reroll_values))
                    else:
                        # The approved Stage 05 engine charges -10 and stays in place for an unavailable reroll.
                        q_reroll = float(rewards["invalid"])
                        if t > 1:
                            q_reroll += gamma * values[t - 1, pos, 1:7, 0].mean()

                    if q_reroll > q_accept + 1e-12:
                        values[t, pos, die, resource] = q_reroll
                        policy[t, pos, die, resource] = 1
                    else:
                        values[t, pos, die, resource] = q_accept
                        policy[t, pos, die, resource] = 0

    expected_start = float(values[horizon, 1, 1:7, 1].mean())
    return values, policy, expected_start


def solve_shield_dp(board, rewards, gamma, horizon):
    n = board.n
    rules = Rules(board, rewards)
    values = np.zeros((horizon + 1, n + 1, 2), dtype=np.float64)
    policy = np.zeros((horizon + 1, n + 1, 2), dtype=np.int8)

    for t in range(1, horizon + 1):
        for pos in range(1, n):
            for resource in (0, 1):
                q_values = []
                for action in range(12):
                    use_shield = action >= 6
                    die = action % 6 + 1
                    if use_shield and resource == 0:
                        next_pos = pos
                        reward = float(rewards["invalid"])
                        terminated = False
                        next_resource = 0
                    else:
                        tr = rules.transition(pos, die - 1)
                        next_pos = tr.position
                        reward = float(tr.reward)
                        terminated = bool(tr.terminated)
                        next_resource = 0 if use_shield else resource
                        if use_shield and tr.event == "snake":
                            next_pos = tr.target
                            reward = float(rewards["normal"])
                            terminated = (next_pos == n)
                    q = reward
                    if not terminated and t > 1:
                        q += gamma * values[t - 1, next_pos, next_resource]
                    q_values.append(q)
                best = int(np.argmax(q_values))
                policy[t, pos, resource] = best
                values[t, pos, resource] = q_values[best]

    return values, policy, float(values[horizon, 1, 1])


def solve_competitive_dp(board, rewards, gamma, horizon):
    n = board.n
    rules = Rules(board, rewards)
    opponent_next = np.zeros(n + 1, dtype=np.int32)
    opponent_loss = np.zeros(n + 1, dtype=bool)
    for opponent_pos in range(1, n):
        outcomes = [rules.transition(opponent_pos, a) for a in range(6)]
        chosen = max(outcomes, key=lambda item: (item.reward, item.position, -item.die))
        opponent_next[opponent_pos] = chosen.position
        opponent_loss[opponent_pos] = chosen.terminated

    player_next = np.zeros((n - 1, 6), dtype=np.int32)
    player_reward = np.zeros((n - 1, 6), dtype=np.float64)
    player_terminated = np.zeros((n - 1, 6), dtype=bool)
    for pos in range(1, n):
        for action in range(6):
            tr = rules.transition(pos, action)
            player_next[pos - 1, action] = tr.position
            player_reward[pos - 1, action] = tr.reward
            player_terminated[pos - 1, action] = tr.terminated

    values = np.zeros((horizon + 1, n + 1, n + 1), dtype=np.float64)
    policy = np.zeros((horizon + 1, n + 1, n + 1), dtype=np.int8)
    opp_next_vec = opponent_next[1:n]
    opp_loss_vec = opponent_loss[1:n]
    nonloss_cols = np.where(~opp_loss_vec)[0]
    loss_cols = np.where(opp_loss_vec)[0]

    for t in range(1, horizon + 1):
        q_all = np.empty((6, n - 1, n - 1), dtype=np.float64)
        for action in range(6):
            pnext = player_next[:, action]
            preward = player_reward[:, action]
            pterm = player_terminated[:, action]
            if t > 1:
                future = values[t - 1, pnext[:, None], opp_next_vec[None, :]]
                q = preward[:, None] + gamma * future
            else:
                q = np.broadcast_to(preward[:, None], (n - 1, n - 1)).copy()
            term_rows = np.where(pterm)[0]
            if len(term_rows):
                q[term_rows, :] = preward[term_rows, None]
            nonterm_rows = np.where(~pterm)[0]
            if len(nonterm_rows) and len(loss_cols):
                q[np.ix_(nonterm_rows, loss_cols)] = -100.0
            q_all[action] = q
        best = np.argmax(q_all, axis=0).astype(np.int8)
        best_values = np.take_along_axis(q_all, best[None, :, :], axis=0)[0]
        values[t, 1:n, 1:n] = best_values
        policy[t, 1:n, 1:n] = best

    return values, policy, float(values[horizon, 1, 1])


def model_policy(model):
    def act(obs, info, rng):
        action, _ = model.predict(obs, deterministic=True)
        return int(np.asarray(action).reshape(-1)[0])
    return act


def _summary_fields(rows, prefix=""):
    df = pd.DataFrame(rows)
    if df.empty:
        return {}
    def mean(col):
        return float(df[col].mean()) if col in df else float("nan")
    def sd(col):
        return float(df[col].std(ddof=1)) if col in df and len(df) > 1 else 0.0
    successful = df[df.success == 1]
    return {
        prefix + "evaluation_n": int(len(df)),
        prefix + "success_rate": mean("success"),
        prefix + "loss_rate": mean("loss"),
        prefix + "timeout_rate": mean("timeout"),
        prefix + "moves_mean": mean("moves"),
        prefix + "moves_sd": sd("moves"),
        prefix + "successful_moves_mean": float(successful.moves.mean()) if len(successful) else float("nan"),
        prefix + "reward_mean": mean("reward"),
        prefix + "discounted_return_mean": mean("discounted_return"),
        prefix + "resource_uses_mean": mean("resource_uses"),
        prefix + "invalid_resource_requests_mean": mean("invalid_resource_requests"),
        prefix + "shield_blocks_mean": mean("shield_blocks"),
        prefix + "opponent_wins_rate": mean("opponent_wins"),
        prefix + "oracle_return_mean": mean("oracle_return"),
        prefix + "return_gap_mean": mean("return_gap"),
        prefix + "bfs_moves_mean": mean("bfs_moves"),
        prefix + "moves_gap_mean": mean("moves_gap"),
    }


def evaluate_model_final(model, mode, board, pools, records, rewards, gamma, horizon, eval_seed_base):
    rows = []
    policy = model_policy(model)

    if mode == "stochastic":
        _, _, oracle = solve_stochastic_dp(board, rewards, gamma, horizon)
        for i in range(100):
            seed = int(eval_seed_base + i)
            factory = make_env_factory(board, rewards, horizon, mode)
            row = run_episode(factory, policy, gamma, seed, mode)
            row.update(
                split="test", board_id=f"core-{board.n}", eval_seed=seed,
                oracle_return=oracle, return_gap=oracle-row["discounted_return"]
            )
            rows.append(row)
        return rows

    if mode == "shield":
        values, dp_policy, oracle = solve_shield_dp(board, rewards, gamma, horizon)
        seed = int(eval_seed_base + 500)
        factory = make_env_factory(board, rewards, horizon, mode)
        row = run_episode(factory, policy, gamma, seed, mode)
        row.update(split="test", board_id=f"core-{board.n}", eval_seed=seed,
                   oracle_return=oracle, return_gap=oracle-row["discounted_return"])
        rows.append(row)
        return rows

    if mode == "competitive":
        _, _, oracle = solve_competitive_dp(board, rewards, gamma, horizon)
        seed = int(eval_seed_base + 700)
        factory = make_env_factory(board, rewards, horizon, mode)
        row = run_episode(factory, policy, gamma, seed, mode)
        row.update(split="test", board_id=f"core-{board.n}", eval_seed=seed,
                   oracle_return=oracle, return_gap=oracle-row["discounted_return"])
        rows.append(row)
        return rows

    if mode == "dynamic":
        selections = {
            "train": list(zip(records[board.n]["train"][:50], pools[board.n]["train"][:50])),
            "validation": list(zip(records[board.n]["validation"], pools[board.n]["validation"])),
            "test": list(zip(records[board.n]["test"], pools[board.n]["test"])),
        }
        for split, pairs in selections.items():
            for i, (record, eval_board) in enumerate(pairs):
                plan = planners(eval_board, rewards, gamma, horizon)
                factory = make_env_factory(eval_board, rewards, horizon, "dynamic", pool=[eval_board])
                seed = int(eval_seed_base + board.n * 10000 + (0 if split == "train" else 1000 if split == "validation" else 2000) + i)
                row = run_episode(factory, policy, gamma, seed, mode)
                row.update(
                    split=split,
                    board_id=record["board_id"],
                    eval_seed=seed,
                    oracle_return=float(plan["finite_return"]),
                    return_gap=float(plan["finite_return"] - row["discounted_return"]),
                    bfs_moves=int(plan["bfs_moves"]),
                    moves_gap=(int(row["moves"] - plan["bfs_moves"]) if row["success"] else np.nan),
                )
                rows.append(row)
        return rows

    raise ValueError(f"Unknown advanced mode: {mode}")


def _probe_factory(mode, board, pools, records, rewards, horizon):
    if mode == "dynamic":
        validation_board = pools[board.n]["validation"][0]
        return make_env_factory(validation_board, rewards, horizon, mode, pool=[validation_board])
    return make_env_factory(board, rewards, horizon, mode)


def _aggregate_run(run_meta, eval_rows):
    row = dict(run_meta)
    if run_meta["mode"] == "dynamic":
        by_split = {s: [x for x in eval_rows if x["split"] == s] for s in ("train", "validation", "test")}
        for split, items in by_split.items():
            stats = _summary_fields(items, prefix=split + "_")
            row.update(stats)
        row.update(_summary_fields(by_split["test"]))
        row["generalization_gap_success"] = row["train_success_rate"] - row["test_success_rate"]
        row["generalization_gap_return"] = row["train_discounted_return_mean"] - row["test_discounted_return_mean"]
    else:
        row.update(_summary_fields(eval_rows))
    return row


def _run_fingerprint(input_manifest_sha, config, mode, board, algo, seed, code_sha, versions):
    spec = {
        "input_manifest_sha256": input_manifest_sha,
        "config": config,
        "mode": mode,
        "board": int(board),
        "algorithm": algo,
        "seed": int(seed),
        "budget": int(config["training_interactions"]),
        "checkpoint_interval": int(config["checkpoint_interval"]),
        "hyperparameters": HP[algo],
        "source_sha256": code_sha,
        "versions": versions,
    }
    return sha256_bytes(json.dumps(spec, sort_keys=True, default=str).encode("utf-8"))


def _training_versions():
    import stable_baselines3, gymnasium
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "gymnasium": gymnasium.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "device": "cpu",
        "torch_threads": int(torch.get_num_threads()),
    }


def _load_cached_run(cache_path, model_path, fingerprint_value):
    if not cache_path.is_file() or not model_path.is_file():
        return None
    try:
        record = json_gz_read(cache_path)
        if record.get("fingerprint") != fingerprint_value:
            return None
        if sha256_file(model_path) != record.get("model_sha256"):
            return None
        return record
    except Exception:
        return None


def train_one(project_data, mode, board_n, algo, seed, candidate_root, input_manifest_sha, code_sha, versions):
    cfg = project_data["config"]
    board = project_data["boards"][int(board_n)]
    pools = project_data["dynamic_pools"]
    records = project_data["dynamic_records"]
    gamma = float(cfg["gamma"])
    budget = int(cfg["training_interactions"])
    interval = int(cfg["checkpoint_interval"])
    horizon = int(cfg["max_steps_factor"] * board.n)
    run_id = f"adv-{mode}-{board.n}-{algo.lower()}-{int(seed)}"
    model_path = Path(candidate_root) / "models" / f"{run_id}.zip"
    cache_path = Path(candidate_root) / "cache" / f"{run_id}.json.gz"

    if mode == "dynamic":
        train_pool = pools[board.n]["train"]
    else:
        train_pool = None
    train_factory = make_env_factory(board, cfg["rewards"], horizon, mode, pool=train_pool)
    probe_factory = _probe_factory(mode, board, pools, records, cfg["rewards"], horizon)
    eval_seed_base = int(cfg["evaluation_seed_base"] + board.n * 1000 + (0 if mode == "stochastic" else 100 if mode == "shield" else 200 if mode == "dynamic" else 300))
    fingerprint_value = _run_fingerprint(
        input_manifest_sha, cfg, mode, board.n, algo, seed, code_sha, versions
    )

    cached = _load_cached_run(cache_path, model_path, fingerprint_value)
    if cached is not None:
        return cached

    model_path.parent.mkdir(parents=True, exist_ok=True)
    log_env = AdvancedTrainingLog(train_factory(), gamma, mode)
    model = make_model(algo, log_env, seed, gamma)
    callback = AdvancedCheckpointCallback(
        probe_factory, gamma, mode, interval, eval_seed_base, run_id, log_env
    )
    started = time.perf_counter()
    model.learn(total_timesteps=budget, callback=callback, log_interval=None)
    callback.record(model.num_timesteps)
    wall_seconds = time.perf_counter() - started - callback.eval_seconds

    if int(model.num_timesteps) != budget or int(log_env.interactions) != budget:
        raise AssertionError(f"{run_id}: interaction budget mismatch ({model.num_timesteps}, {log_env.interactions})")
    partial_moves = int(log_env.moves)
    completed_moves = int(sum(ep["moves"] for ep in log_env.episodes))
    if completed_moves + partial_moves != budget:
        raise AssertionError(f"{run_id}: episode/partial interaction accounting failed.")
    expected_checkpoints = list(range(0, budget + 1, interval))
    if [int(x["interactions"]) for x in callback.rows] != expected_checkpoints:
        raise AssertionError(f"{run_id}: checkpoint schedule mismatch.")

    model.save(str(model_path))
    model_sha = sha256_file(model_path)
    restored = CLASSES[algo].load(str(model_path), device="cpu")

    probe_seed = eval_seed_base
    replay_a = run_episode(probe_factory, model_policy(model), gamma, probe_seed, mode, trace=True)
    replay_b = run_episode(probe_factory, model_policy(restored), gamma, probe_seed, mode, trace=True)
    if replay_a["trace"] != replay_b["trace"]:
        raise AssertionError(f"{run_id}: saved model replay mismatch.")

    final_eval = evaluate_model_final(
        restored, mode, board, pools, records, cfg["rewards"], gamma, horizon,
        int(cfg["evaluation_seed_base"] + board.n * 100000 + (0 if mode == "stochastic" else 10000 if mode == "shield" else 20000 if mode == "dynamic" else 30000))
    )
    for eval_row in final_eval:
        eval_row.update({
            "run_id": run_id, "mode": mode, "board": int(board.n),
            "algorithm": algo, "seed": int(seed),
        })
    run_meta = {
        "run_id": run_id,
        "mode": mode,
        "board": int(board.n),
        "algorithm": algo,
        "seed": int(seed),
        "interactions": int(model.num_timesteps),
        "completed_training_episodes": int(len(log_env.episodes)),
        "partial_episode_moves": partial_moves,
        "training_seconds": float(wall_seconds),
        "checkpoint_count": int(len(callback.rows)),
        "gamma": gamma,
        "max_steps": horizon,
        "hyperparameters": HP[algo],
        "model_sha256": model_sha,
        "probe_replay_verified": True,
    }
    summary = _aggregate_run(run_meta, final_eval)
    record = {
        "run_id": run_id,
        "fingerprint": fingerprint_value,
        "model_sha256": model_sha,
        "run_summary": summary,
        "training_episodes": log_env.episodes,
        "checkpoints": callback.rows,
        "evaluation_episodes": final_eval,
        "probe_replay_trace": replay_a["trace"],
    }
    json_gz_write(cache_path, record)

    if hasattr(model, "get_env") and model.get_env() is not None:
        model.get_env().close()
    del restored, model
    return record


def build_run_manifest(config):
    rows = []
    for mode in MODES:
        for n in (30, 50, 100):
            for algo in ("DQN", "PPO", "A2C"):
                for seed in config["training_seeds"]:
                    rows.append({
                        "run_id": f"adv-{mode}-{n}-{algo.lower()}-{seed}",
                        "mode": mode,
                        "board": n,
                        "algorithm": algo,
                        "seed": int(seed),
                        "budget": int(config["training_interactions"]),
                        "checkpoint_interval": int(config["checkpoint_interval"]),
                        "status": "planned",
                    })
    return pd.DataFrame(rows)


def run_selected_modes(project_data, candidate_root, modes_to_run):
    root = Path(candidate_root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "models").mkdir(exist_ok=True)
    (root / "cache").mkdir(exist_ok=True)
    (root / "artifacts").mkdir(exist_ok=True)
    cfg = project_data["config"]
    manifest_sha = project_data["summary"]["input_manifest_sha256"]
    torch.set_num_threads(1)
    versions = _training_versions()

    # Hash all implementation inputs that affect behavior.
    source_paths = [
        project_data["root"] / "src/dicemind/core.py",
        project_data["root"] / "src/dicemind/advanced.py",
        project_data["root"] / "src/dicemind/advanced_env.py",
        project_data["root"] / "src/dicemind/advanced_qa.py",
        project_data["root"] / "src/dicemind/deep.py",
        project_data["root"] / "configs/project_config.json",
        project_data["root"] / "artifacts/stage05/dynamic_boards.json",
        Path(__file__),
    ]
    code_sha = sha256_bytes("".join(sha256_file(x) for x in source_paths).encode("utf-8"))

    full_manifest = build_run_manifest(cfg)
    full_manifest.to_csv(root / "artifacts/advanced_run_manifest.csv", index=False)
    selected = set(modes_to_run)
    unknown = selected - set(MODES)
    if unknown:
        raise ValueError(f"Unknown modes requested: {sorted(unknown)}")

    for mode in MODES:
        if mode not in selected:
            continue
        subset = full_manifest[full_manifest["mode"] == mode]
        print(f"\nSTAGE 07 MODE: {mode} | {len(subset)} runs | {len(subset)*cfg['training_interactions']:,} interactions", flush=True)
        for row in subset.to_dict("records"):
            record = train_one(
                project_data, mode, int(row["board"]), row["algorithm"], int(row["seed"]),
                root, manifest_sha, code_sha, versions
            )
            print(
                record["run_id"],
                "success", round(record["run_summary"]["success_rate"], 3),
                "timeout", round(record["run_summary"]["timeout_rate"], 3),
                "return", round(record["run_summary"]["discounted_return_mean"], 3),
                "sec", round(record["run_summary"]["training_seconds"], 1),
                flush=True,
            )
        export_progress(root)

    export_progress(root)
    complete = len(list((root / "cache").glob("adv-*.json.gz")))
    return {"completed_cached_runs": complete, "expected_runs": 180, "modes_requested": list(modes_to_run)}


def export_progress(candidate_root):
    root = Path(candidate_root)
    records = []
    for cache in sorted((root / "cache").glob("adv-*.json.gz")):
        try:
            records.append(json_gz_read(cache))
        except Exception as exc:
            print("WARNING: unreadable cache", cache.name, str(exc))
    summaries = [x["run_summary"] for x in records]
    train_eps = [row for x in records for row in x["training_episodes"]]
    checkpoints = [row for x in records for row in x["checkpoints"]]
    evals = [row for x in records for row in x["evaluation_episodes"]]
    probe_traces = {x["run_id"]: x.get("probe_replay_trace", []) for x in records}
    pd.DataFrame(summaries).sort_values(["mode", "board", "algorithm", "seed"]).to_csv(
        root / "artifacts/advanced_final_runs.csv", index=False
    )
    pd.DataFrame(train_eps).to_csv(
        root / "artifacts/advanced_training_episodes.csv.gz", index=False, compression="gzip"
    )
    pd.DataFrame(checkpoints).to_csv(
        root / "artifacts/advanced_checkpoints.csv", index=False
    )
    pd.DataFrame(evals).to_csv(
        root / "artifacts/advanced_eval_episodes.csv.gz", index=False, compression="gzip"
    )
    json_write(root / "artifacts/advanced_policy_probe_traces.json", probe_traces)

    run_manifest_path = root / "artifacts/advanced_run_manifest.csv"
    if run_manifest_path.is_file():
        run_manifest = pd.read_csv(run_manifest_path)
        by_id = {x["run_id"]: x for x in records}
        for col in ("fingerprint", "model_sha256", "interactions", "training_seconds"):
            if col not in run_manifest.columns:
                run_manifest[col] = np.nan
        for idx, row in run_manifest.iterrows():
            item = by_id.get(row["run_id"])
            if item is None:
                continue
            summary = item["run_summary"]
            run_manifest.at[idx, "status"] = "completed"
            run_manifest.at[idx, "fingerprint"] = item["fingerprint"]
            run_manifest.at[idx, "model_sha256"] = item["model_sha256"]
            run_manifest.at[idx, "interactions"] = int(summary["interactions"])
            run_manifest.at[idx, "training_seconds"] = float(summary["training_seconds"])
        run_manifest.to_csv(run_manifest_path, index=False)


def _baseline_row(mode, board, policy_name, split, board_id, seed, result, oracle_return=np.nan, bfs_moves=np.nan):
    row = {
        "mode": mode,
        "board": int(board),
        "policy": policy_name,
        "split": split,
        "board_id": board_id,
        "eval_seed": int(seed),
        **result,
        "oracle_return": float(oracle_return) if np.isfinite(oracle_return) else np.nan,
    }
    if np.isfinite(bfs_moves):
        row["bfs_moves"] = int(bfs_moves)
        row["moves_gap"] = int(result["moves"] - bfs_moves) if result["success"] else np.nan
    if np.isfinite(oracle_return):
        row["return_gap"] = float(oracle_return - result["discounted_return"])
    return row


def run_baselines(project_data, candidate_root, modes_to_run=None):
    root = Path(candidate_root)
    cfg = project_data["config"]
    rewards = cfg["rewards"]
    gamma = float(cfg["gamma"])
    rows = []
    requested = set(modes_to_run or MODES)

    for n, board in project_data["boards"].items():
        horizon = int(cfg["max_steps_factor"] * n)
        eb = int(cfg["evaluation_seed_base"] + 500000 + n * 1000)

        if "stochastic" in requested:
            _, dp_policy, oracle = solve_stochastic_dp(board, rewards, gamma, horizon)
            def dp_act(obs, info, rng):
                t = horizon - int(info["moves"])
                return int(dp_policy[t, int(info["position"]), int(info["observed_die"]), int(info["resource"])])
            policies = [
                ("always_accept", lambda obs, info, rng: 0),
                ("uniform_accept_reroll", lambda obs, info, rng: int(rng.integers(0, 2))),
                ("finite_horizon_DP", dp_act),
            ]
            for policy_name, policy in policies:
                for i in range(100):
                    seed = eb + i
                    result = run_episode(make_env_factory(board, rewards, horizon, "stochastic"), policy, gamma, seed, "stochastic")
                    rows.append(_baseline_row("stochastic", n, policy_name, "test", f"core-{n}", seed, result, oracle))

        if "shield" in requested:
            _, dp_policy, oracle = solve_shield_dp(board, rewards, gamma, horizon)
            plan = planners(board, rewards, gamma, horizon)
            def dp_act(obs, info, rng):
                t = horizon - int(info["moves"])
                return int(dp_policy[t, int(info["position"]), int(info["resource"])])
            policies = [
                ("BFS_unprotected", lambda obs, info, rng: int(plan["bfs"][int(info["position"]) - 1])),
                ("finite_horizon_DP", dp_act),
            ]
            for policy_name, policy in policies:
                seed = eb + 200
                result = run_episode(make_env_factory(board, rewards, horizon, "shield"), policy, gamma, seed, "shield")
                rows.append(_baseline_row("shield", n, policy_name, "test", f"core-{n}", seed, result, oracle))

        if "competitive" in requested:
            _, dp_policy, oracle = solve_competitive_dp(board, rewards, gamma, horizon)
            rules = Rules(board, rewards)
            def dp_act(obs, info, rng):
                t = horizon - int(info["moves"])
                return int(dp_policy[t, int(info["position"]), int(info["opponent"])])
            def greedy_act(obs, info, rng):
                pos = int(info["position"])
                outcomes = [rules.transition(pos, a) for a in range(6)]
                chosen = max(outcomes, key=lambda item: (item.reward, item.position, -item.die))
                return int(chosen.die - 1)
            policies = [("finite_horizon_DP", dp_act), ("one_step_greedy", greedy_act)]
            for policy_name, policy in policies:
                seed = eb + 300
                result = run_episode(make_env_factory(board, rewards, horizon, "competitive"), policy, gamma, seed, "competitive")
                rows.append(_baseline_row("competitive", n, policy_name, "test", f"core-{n}", seed, result, oracle))
            for i in range(100):
                seed = eb + 400 + i
                result = run_episode(
                    make_env_factory(board, rewards, horizon, "competitive"),
                    lambda obs, info, rng: int(rng.integers(0, 6)),
                    gamma, seed, "competitive"
                )
                rows.append(_baseline_row("competitive", n, "random", "test", f"core-{n}", seed, result, oracle))

        if "dynamic" in requested:
            selected = {
                "train": list(zip(project_data["dynamic_records"][n]["train"][:50], project_data["dynamic_pools"][n]["train"][:50])),
                "validation": list(zip(project_data["dynamic_records"][n]["validation"], project_data["dynamic_pools"][n]["validation"])),
                "test": list(zip(project_data["dynamic_records"][n]["test"], project_data["dynamic_pools"][n]["test"])),
            }
            for split, pairs in selected.items():
                for i, (record, eval_board) in enumerate(pairs):
                    plan = planners(eval_board, rewards, gamma, horizon)
                    policies = [
                        ("BFS_min_moves", lambda obs, info, rng, p=plan: int(p["bfs"][int(info["position"]) - 1])),
                        ("finite_horizon_DP", lambda obs, info, rng, p=plan, h=horizon: int(p["finite"][h-int(info["moves"])][int(info["position"])-1])),
                    ]
                    seed = eb + 10000 + (0 if split == "train" else 1000 if split == "validation" else 2000) + i
                    for policy_name, policy in policies:
                        result = run_episode(
                            make_env_factory(eval_board, rewards, horizon, "dynamic", pool=[eval_board]),
                            policy, gamma, seed, "dynamic"
                        )
                        rows.append(_baseline_row(
                            "dynamic", n, policy_name, split, record["board_id"], seed,
                            result, plan["finite_return"], plan["bfs_moves"]
                        ))

    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_csv(root / "artifacts/baseline_eval_episodes.csv.gz", index=False, compression="gzip")
        summary_rows = []
        for keys, group in df.groupby(["mode", "board", "policy", "split"], dropna=False):
            row = dict(zip(["mode", "board", "policy", "split"], keys))
            row.update(_summary_fields(group.to_dict("records")))
            summary_rows.append(row)
        pd.DataFrame(summary_rows).to_csv(root / "artifacts/baseline_eval_summary.csv", index=False)
    return df


_T975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
    14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
    20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def summarize_sample(values):
    x = np.asarray(list(values), dtype=np.float64)
    x = x[np.isfinite(x)]
    n = int(len(x))
    if n == 0:
        return {"n_models": 0, "mean": np.nan, "sd": np.nan, "median": np.nan, "q1": np.nan, "q3": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
    mean = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else 0.0
    half = _T975.get(n - 1, 1.96) * sd / math.sqrt(n) if n > 1 else np.nan
    return {
        "n_models": n,
        "mean": mean,
        "sd": sd,
        "median": float(np.median(x)),
        "q1": float(np.quantile(x, 0.25)),
        "q3": float(np.quantile(x, 0.75)),
        "ci95_low": float(mean - half) if n > 1 else np.nan,
        "ci95_high": float(mean + half) if n > 1 else np.nan,
    }


def exact_permutation_p(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    pooled = np.concatenate([a, b])
    n_a = len(a)
    observed = abs(float(a.mean() - b.mean()))
    count = 0
    total = 0
    idx = range(len(pooled))
    for chosen in itertools.combinations(idx, n_a):
        chosen = np.asarray(chosen, dtype=int)
        mask = np.ones(len(pooled), dtype=bool)
        mask[chosen] = False
        diff = abs(float(pooled[chosen].mean() - pooled[mask].mean()))
        if diff >= observed - 1e-12:
            count += 1
        total += 1
    return float(count / total)


def hedges_g(a, b):
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    va = np.var(a, ddof=1); vb = np.var(b, ddof=1)
    pooled_var = ((len(a)-1)*va + (len(b)-1)*vb) / (len(a)+len(b)-2)
    if pooled_var <= 1e-15:
        return 0.0 if abs(a.mean()-b.mean()) <= 1e-12 else np.nan
    d = (a.mean()-b.mean()) / math.sqrt(pooled_var)
    correction = 1.0 - 3.0 / (4.0*(len(a)+len(b))-9.0)
    return float(correction*d)


def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=np.float64)
    out = np.full(len(p_values), np.nan)
    valid = np.where(np.isfinite(p_values))[0]
    order = valid[np.argsort(p_values[valid])]
    running = 0.0
    m = len(order)
    for rank, idx in enumerate(order):
        value = min(1.0, (m-rank) * p_values[idx])
        running = max(running, value)
        out[idx] = running
    return out


def _finite_mean(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return float(np.mean(finite)) if len(finite) else np.nan


def exact_sign_flip_p(deltas):
    """Exact two-sided sign-flip permutation test for matched seed-level differences."""
    x = np.asarray(deltas, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return np.nan
    observed = abs(float(x.mean()))
    count = 0
    total = 1 << n
    for mask in range(total):
        signed = np.asarray([x[i] if (mask >> i) & 1 else -x[i] for i in range(n)])
        if abs(float(signed.mean())) >= observed - 1e-12:
            count += 1
    return float(count / total)


def analyze_existing(project_data, candidate_root):
    root = Path(candidate_root) / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    fixed = project_data["fixed"].copy()
    metrics = ["success", "moves", "reward", "discounted_return", "converged", "convergence_interactions", "training_seconds"]
    core_rows = []
    for (board, algorithm), group in fixed.groupby(["board", "algorithm"]):
        row = {"board": int(board), "algorithm": algorithm}
        for metric in metrics:
            row.update({metric + "_" + k: v for k, v in summarize_sample(group[metric]).items()})
        core_rows.append(row)
    pd.DataFrame(core_rows).to_csv(root / "core_reanalysis.csv", index=False)

    base_runs = pd.read_csv(project_data["root"] / "artifacts/stage03/baseline_runs.csv")
    baseline_rows = []
    for (board, algorithm), group in base_runs.groupby(["board", "algorithm"]):
        row = {"board": int(board), "policy": algorithm, "episodes": len(group)}
        for metric in ["success", "moves", "reward", "discounted_return", "timeout"]:
            row[metric + "_mean"] = float(group[metric].mean())
            row[metric + "_sd"] = float(group[metric].std(ddof=1)) if len(group) > 1 else 0.0
        row["interpretation"] = "descriptive baseline; episodes are not independent trained models"
        baseline_rows.append(row)
    pd.DataFrame(baseline_rows).to_csv(root / "baseline_reanalysis.csv", index=False)

    core_pairs = []
    core_metrics = ["success", "moves", "discounted_return", "converged", "convergence_interactions"]
    for board, board_group in fixed.groupby("board"):
        algos = sorted(board_group.algorithm.unique())
        for metric in core_metrics:
            for a, b in itertools.combinations(algos, 2):
                xa = board_group[board_group.algorithm == a].sort_values("seed")[metric].astype(float).to_numpy()
                xb = board_group[board_group.algorithm == b].sort_values("seed")[metric].astype(float).to_numpy()
                core_pairs.append({
                    "board": int(board), "metric": metric,
                    "algorithm_a": a, "algorithm_b": b,
                    "n_a_models": int(np.isfinite(xa).sum()), "n_b_models": int(np.isfinite(xb).sum()),
                     "mean_a": _finite_mean(xa), "mean_b": _finite_mean(xb),
                    "mean_difference_a_minus_b": _finite_mean(xa) - _finite_mean(xb),
                    "exact_permutation_p": exact_permutation_p(xa, xb),
                    "hedges_g": hedges_g(xa, xb),
                    "unit": "independently trained model seed; no pairing inferred from equal seed labels",
                })
    core_comp = pd.DataFrame(core_pairs)
    if not core_comp.empty:
        core_comp["holm_adjusted_p"] = np.nan
        for metric, indices in core_comp.groupby("metric").groups.items():
            core_comp.loc[indices, "holm_adjusted_p"] = holm_adjust(core_comp.loc[indices, "exact_permutation_p"].to_numpy())
        core_comp.to_csv(root / "core_pairwise_comparisons.csv", index=False)

    f6 = project_data["stage06"]
    reward_rows = []
    for (board, algorithm), group in f6.groupby(["board", "algorithm"]):
        original = group[group.scheme == "original"].set_index("seed")
        for scheme in ["minimum_moves", "potential"]:
            variant = group[group.scheme == scheme].set_index("seed")
            common = sorted(set(original.index) & set(variant.index))
            for metric in ["success", "moves", "discounted_return", "convergence_interactions", "minimum_move_convergence"]:
                a = variant.loc[common, metric].astype(float).to_numpy()
                b = original.loc[common, metric].astype(float).to_numpy()
                delta = a - b
                finite_delta = delta[np.isfinite(delta)]
                n_delta = int(len(finite_delta))
                mean_delta = float(np.mean(finite_delta)) if n_delta else np.nan
                sd_delta = float(np.std(finite_delta, ddof=1)) if n_delta > 1 else np.nan
                half = (_T975.get(n_delta - 1, 1.96) * sd_delta / math.sqrt(n_delta)) if n_delta > 1 else np.nan
                reward_rows.append({
                    "board": int(board), "algorithm": algorithm, "scheme": scheme, "metric": metric,
                    "paired_seed_count": len(common),
                    "finite_paired_seed_count": n_delta,
                    "mean_variant_minus_original": mean_delta,
                    "sd_paired_delta": sd_delta,
                    "median_paired_delta": float(np.median(finite_delta)) if n_delta else np.nan,
                    "ci95_low": mean_delta - half if n_delta > 1 else np.nan,
                    "ci95_high": mean_delta + half if n_delta > 1 else np.nan,
                    "exact_sign_flip_p": exact_sign_flip_p(delta),
                    "raw_seed_deltas": json.dumps([None if not np.isfinite(x) else float(x) for x in delta]),
                    "interpretation": "within-algorithm/board Stage 06 seed-matched comparison; final outcomes and convergence are distinct endpoints",
                })
    reward_df = pd.DataFrame(reward_rows)
    if not reward_df.empty:
        reward_df["holm_adjusted_p"] = np.nan
        for metric, indices in reward_df.groupby("metric").groups.items():
            reward_df.loc[indices, "holm_adjusted_p"] = holm_adjust(
                reward_df.loc[indices, "exact_sign_flip_p"].to_numpy()
            )
    reward_df.to_csv(root / "reward_ablation_reanalysis.csv", index=False)
    return {
        "core": pd.DataFrame(core_rows),
        "baselines": pd.DataFrame(baseline_rows),
        "reward_ablation": reward_df,
    }


def build_advanced_statistics(candidate_root):
    root = Path(candidate_root) / "artifacts"
    runs_path = root / "advanced_final_runs.csv"
    if not runs_path.is_file():
        raise FileNotFoundError("advanced_final_runs.csv does not exist.")
    runs = pd.read_csv(runs_path)
    expected_metrics = [
        "success_rate", "loss_rate", "timeout_rate", "moves_mean",
        "reward_mean", "discounted_return_mean", "return_gap_mean",
        "resource_uses_mean", "invalid_resource_requests_mean",
    ]
    summary_rows = []
    for (mode, board, algorithm), group in runs.groupby(["mode", "board", "algorithm"]):
        for metric in expected_metrics:
            if metric not in group:
                continue
            values = group[metric].astype(float).to_numpy()
            stats = summarize_sample(values)
            summary_rows.append({"mode": mode, "board": int(board), "algorithm": algorithm, "metric": metric, **stats})
    pd.DataFrame(summary_rows).to_csv(root / "advanced_statistical_summary.csv", index=False)

    comparisons = []
    for (mode, board), group in runs.groupby(["mode", "board"]):
        algos = sorted(group.algorithm.unique())
        for metric in expected_metrics:
            if metric not in group:
                continue
            for a, b in itertools.combinations(algos, 2):
                xa = group[group.algorithm == a].sort_values("seed")[metric].astype(float).to_numpy()
                xb = group[group.algorithm == b].sort_values("seed")[metric].astype(float).to_numpy()
                comparisons.append({
                    "mode": mode, "board": int(board), "metric": metric,
                    "algorithm_a": a, "algorithm_b": b,
                    "n_a_models": int(np.isfinite(xa).sum()), "n_b_models": int(np.isfinite(xb).sum()),
                     "mean_a": _finite_mean(xa), "mean_b": _finite_mean(xb),
                    "mean_difference_a_minus_b": _finite_mean(xa) - _finite_mean(xb),
                    "exact_permutation_p": exact_permutation_p(xa, xb),
                    "hedges_g": hedges_g(xa, xb),
                    "unit": "independently trained model seed; episodes/boards nested within model",
                })
    comp = pd.DataFrame(comparisons)
    if not comp.empty:
        comp["holm_adjusted_p"] = np.nan
        for metric, indices in comp.groupby("metric").groups.items():
            comp.loc[indices, "holm_adjusted_p"] = holm_adjust(comp.loc[indices, "exact_permutation_p"].to_numpy())
        comp.to_csv(root / "advanced_pairwise_comparisons.csv", index=False)

    evals_path = root / "advanced_eval_episodes.csv.gz"
    evals = pd.read_csv(evals_path)
    dynamic = evals[evals["mode"] == "dynamic"]
    if not dynamic.empty:
        per_board = dynamic[dynamic.split == "test"].groupby(
            ["board", "algorithm", "board_id"]
        ).agg(
            model_seed_count=("seed", "nunique") if "seed" in dynamic.columns else ("success", "count"),
            success_rate=("success", "mean"),
            moves_mean=("moves", "mean"),
            discounted_return_mean=("discounted_return", "mean"),
            return_gap_mean=("return_gap", "mean"),
        ).reset_index()
        per_board.to_csv(root / "dynamic_test_board_results.csv", index=False)
    return runs, evals, comp


def run_preflight(project_data):
    rows = []
    cfg = project_data["config"]
    for n, board in project_data["boards"].items():
        horizon = int(cfg["max_steps_factor"] * n)
        for mode in MODES:
            pool = project_data["dynamic_pools"][n]["train"] if mode == "dynamic" else None
            env = AdvancedDiceEnv(board, cfg["rewards"], horizon, mode, pool=pool)
            gym_check(env, skip_render_check=True)
            rows.append({"test": f"{n}/{mode}/gymnasium_checker", "passed": True})
            sb3_check(env, warn=True)
            rows.append({"test": f"{n}/{mode}/sb3_checker", "passed": True})
            obs, info = env.reset(seed=7)
            rows.append({
                "test": f"{n}/{mode}/observation_contract",
                "passed": bool(env.observation_space.contains(obs) and obs.dtype == np.float32),
            })
            env.close()
    if not all(row["passed"] for row in rows):
        raise AssertionError("Stage 07 advanced environment preflight failed.")
    return pd.DataFrame(rows)


def final_qa(project_data, candidate_root):
    root = Path(candidate_root)
    art = root / "artifacts"
    qa = []

    def check(name, ok, detail=""):
        qa.append({"test": name, "passed": bool(ok), "detail": str(detail)})
        if not ok:
            raise AssertionError(f"Stage 07 QA failed: {name} | {detail}")

    runs = pd.read_csv(art / "advanced_final_runs.csv")
    manifest = pd.read_csv(art / "advanced_run_manifest.csv")
    checkpoints = pd.read_csv(art / "advanced_checkpoints.csv")
    evals = pd.read_csv(art / "advanced_eval_episodes.csv.gz")

    expected_ids = set(manifest.run_id)
    check("full advanced run matrix", len(runs) == 180 and set(runs.run_id) == expected_ids,
          f"found {len(runs)} completed runs")
    check("unique run IDs", runs.run_id.nunique() == 180)
    check("exact training interactions", bool((runs.interactions == 51200).all()))
    check("180 x 51,200 total interactions", int(runs.interactions.sum()) == 9216000)
    check("all modes represented", set(runs["mode"]) == set(MODES))
    check("all algorithms represented", set(runs.algorithm) == {"DQN", "PPO", "A2C"})
    check("all board sizes represented", set(runs.board) == {30, 50, 100})
    check("five independent final seeds per cell",
          bool((runs.groupby(["mode", "board", "algorithm"]).seed.nunique() == 5).all()))
    expected_cp = list(range(0, 51201, 2048))
    cp_ok = True
    for run_id, group in checkpoints.groupby("run_id"):
        if sorted(group.interactions.astype(int).tolist()) != expected_cp:
            cp_ok = False
            break
    check("all post-update checkpoint schedules", cp_ok, f"expected {len(expected_cp)} points per run")
    check("expected checkpoint total", len(checkpoints) == 180 * len(expected_cp))
    check("checkpoint coverage for all runs",
          set(checkpoints.run_id) == expected_ids and checkpoints.run_id.nunique() == 180)
    check("all run manifest rows completed",
          len(manifest) == 180 and set(manifest.status) == {"completed"})
    check("evaluation rows finite",
          bool(np.isfinite(evals[["moves", "reward", "discounted_return"]].to_numpy(dtype=float)).all()))
    check("no duplicate evaluation episodes",
          not evals.duplicated(["run_id", "split", "board_id", "eval_seed"]).any())

    for n in (30, 50, 100):
        group = evals[(evals["mode"] == "dynamic") & (evals.board == n)]
        expected_counts = {"train": 50*15, "validation": 50*15, "test": 100*15}
        # Each board size has 3 algorithms x 5 model seeds = 15 models.
        actual = group.groupby("split").size().to_dict()
        check(f"N={n} dynamic held-out evaluation counts",
              actual == expected_counts, f"actual={actual}, expected={expected_counts}")

    for mode, expected_n in [("stochastic", 100), ("shield", 1), ("competitive", 1)]:
        group = evals[evals["mode"] == mode]
        counts = group.groupby("run_id").size()
        check(f"{mode} evaluation episode count",
              len(counts) == 45 and bool((counts == expected_n).all()),
              f"per-run count should be {expected_n}")
    expected_eval_mode_counts = {
        "stochastic": 4500,
        "shield": 45,
        "dynamic": 9000,
        "competitive": 45,
    }
    actual_eval_mode_counts = evals.groupby("mode").size().to_dict()
    check("exact evaluation matrix coverage",
          actual_eval_mode_counts == expected_eval_mode_counts,
          f"actual={actual_eval_mode_counts}, expected={expected_eval_mode_counts}")

    model_files = list((root / "models").glob("adv-*.zip"))
    check("saved model count", len(model_files) == 180, f"found {len(model_files)}")
    trace_path = art / "advanced_policy_probe_traces.json"
    check("probe trace artifact exists", trace_path.is_file())
    probe_traces = json.loads(trace_path.read_text("utf-8")) if trace_path.is_file() else {}
    check("one replay-verified trace per model", len(probe_traces) == 180 and all(probe_traces.values()))
    model_hash_ok = all(
        sha256_file(Path(root / "models" / f"{r.run_id}.zip")) == r.model_sha256
        for r in runs.itertuples()
    )
    check("all saved model hashes", model_hash_ok)

    preflight_path = art / "preflight_qa.csv"
    check("environment preflight artifact exists", preflight_path.is_file())
    pf = pd.read_csv(preflight_path)
    check("environment preflight checks", len(pf) == 36 and bool(pf.passed.all()))
    baseline_path = art / "baseline_eval_episodes.csv.gz"
    check("baseline evaluation artifact exists", baseline_path.is_file())
    baseline = pd.read_csv(baseline_path)
    check("baseline policies cover the four extension modes", set(baseline["mode"]) == set(MODES))
    expected_baseline_mode_counts = {
        "stochastic": 900,
        "shield": 6,
        "dynamic": 1200,
        "competitive": 306,
    }
    actual_baseline_mode_counts = baseline.groupby("mode").size().to_dict()
    check("exact reference baseline evaluation coverage",
          actual_baseline_mode_counts == expected_baseline_mode_counts,
          f"actual={actual_baseline_mode_counts}, expected={expected_baseline_mode_counts}")

    pd.DataFrame(qa).to_csv(art / "qa_results.csv", index=False)
    summary = {
        "PASS": len(qa), "FAIL": 0, "SKIP": 0,
        "gate": "PASS",
        "advanced_runs": 180,
        "new_interactions": 9216000,
        "models": 180,
        "checkpoints": int(len(checkpoints)),
        "evaluation_episodes": int(len(evals)),
        "baseline_evaluation_episodes": int(len(baseline)),
        "primary_unit": "independently trained model seed",
        "status": "CANDIDATE_COMPLETE_PENDING_INDEPENDENT_REVIEW",
        "versions": _training_versions(),
    }
    json_write(art / "qa_summary.json", summary)
    return summary


def export_review_bundle(candidate_root, project_data):
    root = Path(candidate_root)
    art = root / "artifacts"
    inputs = project_data["root"]
    manifest = json.loads((inputs / "manifest.json").read_text("utf-8"))
    json_write(art / "input_manifest_snapshot.json", manifest)
    provenance = {
        "stage": 7,
        "title": "Experimental Benchmarking",
        "status": "CANDIDATE_NOT_APPROVED",
        "input_project_manifest_sha256": project_data["summary"]["input_manifest_sha256"],
        "input_project_status": project_data["summary"],
        "protocol": STAGE07_PROTOCOL,
        "hyperparameters": HP,
        "versions": _training_versions(),
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": 180,
        "interactions": 9216000,
        "note": "This candidate is not published to or merged into the canonical DiceMind project. Previous stages remain untouched.",
    }
    json_write(art / "provenance.json", provenance)
    json_write(art / "stage07_protocol.json", STAGE07_PROTOCOL)
    source_copy = art / "source" / "stage07_runner.py"
    source_copy.parent.mkdir(parents=True, exist_ok=True)
    from shutil import copy2
    copy2(Path(__file__), source_copy)
    json_write(root / "stage07_candidate_status.json", {
        "stage": 7,
        "name": "Experimental Benchmarking",
        "status": "CANDIDATE_COMPLETE_PENDING_INDEPENDENT_REVIEW",
        "approved": False,
        "canonical_project_modified": False,
    })

    manifest_out = []
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.name in ("candidate_manifest.json", "DiceMind_Stage07_Review.zip"):
            continue
        if "cache" in f.parts:
            continue
        rel = f.relative_to(root).as_posix()
        manifest_out.append({"path": rel, "size_bytes": f.stat().st_size, "sha256": sha256_file(f)})
    json_write(art / "candidate_manifest.json", manifest_out)

    zip_path = root / "DiceMind_Stage07_Review.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(root.rglob("*")):
            if not f.is_file() or f == zip_path:
                continue
            if "cache" in f.parts:
                continue
            z.write(f, f.relative_to(root).as_posix())
    return zip_path
