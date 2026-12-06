from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from .engine import observation_size, action_count


ALGORITHM_CLASSES = {
    "DQN": "DQN",
    "PPO": "PPO",
    "A2C": "A2C",
}


def model_filename(mode: str, board: int, algorithm: str, seed: int) -> str:
    return f"adv-{mode}-{int(board)}-{algorithm.lower()}-{int(seed)}.zip"


def model_path(models_root: str | Path, mode: str, board: int, algorithm: str, seed: int) -> Path:
    path = Path(models_root) / model_filename(mode, board, algorithm, seed)
    if not path.is_file():
        raise FileNotFoundError(f"Trained model not found: {path}")
    return path


@lru_cache(maxsize=24)
def _load_model_cached(algorithm: str, absolute_path: str):
    try:
        from stable_baselines3 import DQN, PPO, A2C
    except ImportError as exc:
        raise RuntimeError(
            "Stable-Baselines3 is not installed. Run: pip install -r requirements.txt"
        ) from exc
    classes = {"DQN": DQN, "PPO": PPO, "A2C": A2C}
    if algorithm not in classes:
        raise ValueError(f"Unsupported algorithm: {algorithm}")
    return classes[algorithm].load(absolute_path, device="cpu")


def load_trained_model(models_root: str | Path, mode: str, board: int, algorithm: str, seed: int):
    path = model_path(models_root, mode, board, algorithm, seed)
    model = _load_model_cached(algorithm, str(path.resolve()))
    expected_obs = observation_size(mode, int(board))
    expected_actions = action_count(mode)
    actual_obs = tuple(model.observation_space.shape)
    actual_actions = int(model.action_space.n)
    if actual_obs != (expected_obs,):
        raise ValueError(
            f"Observation mismatch for {path.name}: model={actual_obs}, app={(expected_obs,)}"
        )
    if actual_actions != expected_actions:
        raise ValueError(
            f"Action mismatch for {path.name}: model={actual_actions}, app={expected_actions}"
        )
    return model


def predict_action(model, observation: np.ndarray) -> int:
    obs = np.asarray(observation, dtype=np.float32)
    action, _ = model.predict(obs, deterministic=True)
    return int(np.asarray(action).reshape(-1)[0])
