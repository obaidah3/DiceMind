from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
DATA = ROOT / "data"
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))
from dicemind_app.engine import GameEngine, action_count, observation_size


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def linear_relu(x, state, prefix):
    x = F.linear(x, state[f"{prefix}.0.weight"], state[f"{prefix}.0.bias"])
    x = F.relu(x)
    x = F.linear(x, state[f"{prefix}.2.weight"], state[f"{prefix}.2.bias"])
    return F.relu(x)


def policy_action(algorithm: str, policy_state: dict, observation: np.ndarray) -> int:
    x = torch.as_tensor(observation, dtype=torch.float32).reshape(1, -1)
    with torch.inference_mode():
        if algorithm == "DQN":
            x = linear_relu(x, policy_state, "q_net.q_net")
            q = F.linear(x, policy_state["q_net.q_net.4.weight"], policy_state["q_net.q_net.4.bias"])
            return int(q.argmax(dim=1).item())
        x = linear_relu(x, policy_state, "mlp_extractor.policy_net")
        logits = F.linear(x, policy_state["action_net.weight"], policy_state["action_net.bias"])
        return int(logits.argmax(dim=1).item())


def onehot(pos: int, size: int) -> np.ndarray:
    x = np.zeros(size, dtype=np.float32)
    x[pos - 1] = 1.0
    return x


def trace_observation(mode: str, size: int, row: dict, prior_resource: int, prior_opponent: int):
    t = np.asarray([max(0.0, 1.0 - (int(row["move"]) - 1) / (2 * size))], dtype=np.float32)
    pos = onehot(int(row["position_before"]), size)
    if mode == "stochastic":
        die = onehot(int(row["observed_die"]), 6)
        return np.concatenate([pos, die, np.asarray([prior_resource], dtype=np.float32), t])
    if mode == "shield":
        return np.concatenate([pos, np.asarray([prior_resource], dtype=np.float32), t])
    if mode == "competitive":
        opp = onehot(prior_opponent, size)
        return np.concatenate([pos, opp, t])
    raise ValueError(mode)


def main():
    registry_path = MODELS / "model_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    assert len(registry) == 180, f"Expected 180 models; got {len(registry)}"

    failures = []
    checked = 0
    total_inference = 0
    torch.set_num_threads(1)

    for entry in registry:
        path = MODELS / entry["filename"]
        try:
            assert path.is_file()
            assert path.stat().st_size == entry["size_bytes"]
            assert sha256(path) == entry["sha256"]
            with zipfile.ZipFile(path) as archive:
                assert archive.testzip() is None
                assert archive.read("_stable_baselines3_version").decode().strip() == "2.9.2"
                policy = torch.load(io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=False)
            first = "q_net.q_net.0.weight" if entry["algorithm"] == "DQN" else "mlp_extractor.policy_net.0.weight"
            output = "q_net.q_net.4.weight" if entry["algorithm"] == "DQN" else "action_net.weight"
            assert tuple(policy[first].shape) == (64, entry["observation_dim"])
            assert tuple(policy[output].shape) == (entry["action_count"], 64)
            # A deterministic synthetic observation confirms policy forward execution.
            obs = np.zeros(entry["observation_dim"], dtype=np.float32)
            obs[0] = 1.0
            obs[-1] = 1.0
            action = policy_action(entry["algorithm"], policy, obs)
            assert 0 <= action < entry["action_count"]
            total_inference += 1
            checked += 1
        except Exception as exc:
            failures.append({"model": entry.get("filename"), "error": repr(exc)})

    assert not failures, json.dumps(failures[:5], indent=2)

    # Compare reconstructed observations against archived action traces where
    # the Stage 05 board state can be reconstructed from the review artifact.
    archive_path = DATA / "advanced_policy_probe_traces.json"
    parity = []
    if archive_path.exists():
        traces = json.loads(archive_path.read_text(encoding="utf-8"))
        for key in [
            "adv-stochastic-30-dqn-42",
            "adv-shield-30-dqn-42",
            "adv-competitive-30-dqn-42",
        ]:
            if key not in traces:
                continue
            _, mode, size_s, alg, seed_s = key.split("-")
            size = int(size_s)
            entry = next(x for x in registry if x["mode"] == mode and x["board"] == size and x["algorithm"] == alg.upper() and x["seed"] == int(seed_s))
            path = MODELS / entry["filename"]
            with zipfile.ZipFile(path) as z:
                state = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=False)
            resource = 1
            opponent = 1
            matched = 0
            for row in traces[key]:
                obs = trace_observation(mode, size, row, resource, opponent)
                pred = policy_action(alg.upper(), state, obs)
                matched += int(pred == int(row["action"]))
                resource = int(row.get("resource_after", resource))
                opponent = int(row.get("opponent_after", opponent))
            parity.append({"probe": key, "matched": matched, "total": len(traces[key]), "rate": matched / max(1, len(traces[key]))})

    # Load benchmark files and assert their expected coverage.
    runs = pd.read_csv(DATA / "advanced_final_runs.csv")
    pairwise = pd.read_csv(DATA / "advanced_pairwise_comparisons.csv")
    stats = pd.read_csv(DATA / "advanced_statistical_summary.csv")
    assert len(runs) == 180 and runs["run_id"].nunique() == 180
    assert int(runs["interactions"].sum()) == 9_216_000
    assert len(pairwise) == 324 and len(stats) == 324
    assert set(runs["mode"].unique()) == {"stochastic", "shield", "dynamic", "competitive"}

    qa_summary = json.loads((DATA / "qa_summary.json").read_text(encoding="utf-8"))
    checks = {
        "model_files_hash_crc_and_forward": checked == 180,
        "all_180_model_files_checked": checked == 180,
        "run_matrix_complete": len(runs) == 180,
        "interaction_budget_exact": int(runs["interactions"].sum()) == 9_216_000,
        "statistical_artifacts_present": len(pairwise) == 324 and len(stats) == 324,
        "stage07_qa_preserved": qa_summary.get("PASS") == 43 and qa_summary.get("FAIL") == 0,
    }
    if not all(checks.values()):
        raise AssertionError(checks)

    result = {
        "status": "PASS",
        "checks": checks,
        "models": checked,
        "synthetic_policy_forward_passes": total_inference,
        "probe_action_parity": parity,
        "note": "Stable-Baselines3 package is not installed in the build container; every SB3 policy.pth state dictionary was hash/CRC checked, shape-checked, and executed through its recorded MLP architecture. Final Stable-Baselines3 .load() remains a deployment-runtime check.",
    }
    (ROOT / "qa" / "release_validation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
