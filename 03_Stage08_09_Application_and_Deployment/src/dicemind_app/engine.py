from __future__ import annotations

from dataclasses import dataclass, field
from collections import deque
from typing import Optional

import numpy as np


FIXED_BOARDS = {
    30: {
        "snakes": {14: 5, 22: 11, 28: 17},
        "ladders": {3: 12, 8: 19, 16: 25},
    },
    50: {
        "snakes": {14: 5, 23: 10, 34: 21, 42: 29, 48: 37},
        "ladders": {3: 12, 8: 20, 17: 30, 27: 39, 36: 46},
    },
    100: {
        "snakes": {17: 6, 29: 13, 38: 22, 49: 32, 61: 44, 74: 53, 87: 66, 97: 79},
        "ladders": {3: 15, 9: 26, 19: 35, 31: 47, 43: 59, 55: 72, 68: 84, 81: 94},
    },
}

BFS_ORACLES = {
    30: {"moves": 3, "dice": [2, 4, 5], "path": [1, 12, 25, 30], "dp_return": 133.49},
    50: {"moves": 4, "dice": [2, 5, 6, 4], "path": [1, 12, 30, 46, 50], "dp_return": 149.4853},
    100: {"moves": 8, "dice": [3, 5, 5, 3, 5, 3, 6, 6], "path": [1, 4, 26, 47, 50, 72, 75, 94, 100], "dp_return": 150.610174},
}

MODES = ("deterministic", "stochastic", "shield", "dynamic", "competitive")
ALGORITHMS = ("DQN", "PPO", "A2C")
SEEDS = (42, 123, 2026, 31415, 27182)


@dataclass(frozen=True)
class BoardSpec:
    size: int
    snakes: dict[int, int]
    ladders: dict[int, int]
    label: str = "Fixed reference board"
    board_id: str = "fixed"

    def jump_map(self) -> np.ndarray:
        """Signed normalized jump displacement, indexed by square - 1."""
        result = np.zeros(self.size, dtype=np.float32)
        for origin, destination in self.ladders.items():
            result[origin - 1] = (destination - origin) / self.size
        for origin, destination in self.snakes.items():
            result[origin - 1] = (destination - origin) / self.size
        return result


def fixed_board(size: int) -> BoardSpec:
    if size not in FIXED_BOARDS:
        raise ValueError(f"Unsupported fixed board size: {size}")
    raw = FIXED_BOARDS[size]
    return BoardSpec(size, dict(raw["snakes"]), dict(raw["ladders"]))


def transition(position: int, die: int, board: BoardSpec, shield: bool = False):
    """One non-chained dice transition. Returns (position, reward, event, target)."""
    n = board.size
    if not 1 <= die <= 6:
        raise ValueError("Die value must be between 1 and 6")
    target = position + die
    if target > n:
        return position, -10.0, "invalid", target
    if target == n:
        return n, 100.0, "goal", target
    if target in board.ladders:
        destination = board.ladders[target]
        if destination == n:
            return n, 100.0, "goal", target
        return destination, 20.0, "ladder", target
    if target in board.snakes:
        if shield:
            return target, -1.0, "shield_block", target
        destination = board.snakes[target]
        if destination == n:
            return n, 100.0, "goal", target
        return destination, -20.0, "snake", target
    return target, -1.0, "normal", target


def shortest_path(board: BoardSpec, start: int = 1):
    """BFS shortest-move path; this is a move-count oracle, not a reward oracle."""
    if start == board.size:
        return []
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        position, actions = queue.popleft()
        for die in range(1, 7):
            nxt, _, event, _ = transition(position, die, board)
            if nxt == board.size:
                return actions + [die]
            if nxt != position and nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, actions + [die]))
    return None


def _all_positions_reach_goal(board: BoardSpec) -> bool:
    return all(shortest_path(board, p) is not None for p in range(1, board.size + 1))


def generate_demo_dynamic_board(size: int, seed: int) -> BoardSpec:
    """Create a reproducible demo-only dynamic board.

    The original Stage 05 dynamic-board pool is not included in the Stage 07 review
    archive. This generator creates a new application demo board with the same
    observation representation and board-size-specific jump counts, but it is not
    presented as one of the official Stage 05 train/validation/test boards.
    """
    if size not in FIXED_BOARDS:
        raise ValueError(f"Unsupported board size: {size}")
    counts = {30: 3, 50: 5, 100: 8}
    count = counts[size]
    rng = np.random.default_rng(int(seed))
    for attempt in range(500):
        starts = rng.choice(np.arange(3, size - 1), size=2 * count, replace=False).tolist()
        starts.sort()
        snake_starts = starts[:count]
        ladder_starts = starts[count:]
        used = set(starts)
        snakes: dict[int, int] = {}
        ladders: dict[int, int] = {}
        ok = True
        for origin in snake_starts:
            candidates = [x for x in range(2, origin - 1) if x not in used and x not in snakes.values()]
            if not candidates:
                ok = False
                break
            destination = int(rng.choice(candidates))
            snakes[origin] = destination
        if not ok:
            continue
        for origin in ladder_starts:
            candidates = [x for x in range(origin + 2, size) if x not in used and x not in ladders.values()]
            if not candidates:
                ok = False
                break
            destination = int(rng.choice(candidates))
            ladders[origin] = destination
        if not ok:
            continue
        # Do not allow jump destinations to be jump origins: one jump per turn remains unambiguous.
        if set(list(snakes.values()) + list(ladders.values())) & used:
            continue
        board = BoardSpec(size, snakes, ladders, "Generated demo board", f"demo-{size}-{seed}")
        if _all_positions_reach_goal(board):
            return board
    # A deterministic safe fallback uses the approved fixed map while retaining a distinct demo label.
    base = fixed_board(size)
    return BoardSpec(size, base.snakes, base.ladders, "Demo fallback (fixed map)", f"demo-fallback-{size}-{seed}")


def observation_size(mode: str, size: int) -> int:
    return {
        "deterministic": size,
        "stochastic": size + 8,
        "shield": size + 2,
        "dynamic": 2 * size + 1,
        "competitive": 2 * size + 1,
    }[mode]


def action_count(mode: str) -> int:
    return {"deterministic": 6, "stochastic": 2, "shield": 12, "dynamic": 6, "competitive": 6}[mode]


@dataclass
class GameEngine:
    size: int = 30
    mode: str = "stochastic"
    seed: int = 42
    dynamic_board_seed: Optional[int] = None
    board: Optional[BoardSpec] = None
    horizon_factor: int = 2
    position: int = 1
    opponent_position: int = 1
    moves: int = 0
    reward_total: float = 0.0
    reroll_available: bool = True
    shield_available: bool = True
    visible_die: Optional[int] = None
    done: bool = False
    outcome: str = "in_progress"
    history: list[dict] = field(default_factory=list)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"Unknown mode: {self.mode}")
        if self.size not in (30, 50, 100):
            raise ValueError("Board size must be 30, 50, or 100")
        self.rng = np.random.default_rng(int(self.seed))
        self.horizon = int(self.horizon_factor * self.size)
        if self.mode == "dynamic":
            dseed = self.seed if self.dynamic_board_seed is None else self.dynamic_board_seed
            self.board = self.board or generate_demo_dynamic_board(self.size, dseed)
        else:
            self.board = self.board or fixed_board(self.size)
        self._validate_board()
        if self.mode == "stochastic":
            self.visible_die = int(self.rng.integers(1, 7))

    def _validate_board(self):
        assert self.board is not None
        n = self.board.size
        starts = set(self.board.snakes) | set(self.board.ladders)
        destinations = list(self.board.snakes.values()) + list(self.board.ladders.values())
        if self.board.size != self.size:
            raise ValueError("Board size does not match engine size")
        if set(self.board.snakes) & set(self.board.ladders):
            raise ValueError("A square cannot be both a snake and ladder head")
        for origin, dest in list(self.board.snakes.items()) + list(self.board.ladders.items()):
            if not (1 < origin < n and 1 < dest < n and origin != dest):
                raise ValueError(f"Invalid jump {origin}->{dest}")
        if set(destinations) & starts:
            # Fixed boards intentionally avoid chained jumps; reject an ambiguous board.
            raise ValueError("Jump destinations cannot also be jump origins")

    @property
    def remaining_fraction(self) -> float:
        return max(0.0, (self.horizon - self.moves) / self.horizon)

    def observation(self) -> np.ndarray:
        onehot = np.zeros(self.size, dtype=np.float32)
        onehot[self.position - 1] = 1.0
        time_left = np.asarray([self.remaining_fraction], dtype=np.float32)
        if self.mode == "deterministic":
            obs = onehot
        elif self.mode == "stochastic":
            die = np.zeros(6, dtype=np.float32)
            die[int(self.visible_die) - 1] = 1.0
            resource = np.asarray([float(self.reroll_available)], dtype=np.float32)
            obs = np.concatenate([onehot, die, resource, time_left])
        elif self.mode == "shield":
            resource = np.asarray([float(self.shield_available)], dtype=np.float32)
            obs = np.concatenate([onehot, resource, time_left])
        elif self.mode == "dynamic":
            obs = np.concatenate([onehot, self.board.jump_map(), time_left])
        elif self.mode == "competitive":
            opponent = np.zeros(self.size, dtype=np.float32)
            opponent[self.opponent_position - 1] = 1.0
            obs = np.concatenate([onehot, opponent, time_left])
        else:
            raise RuntimeError("Unsupported mode")
        expected = observation_size(self.mode, self.size)
        if obs.shape != (expected,) or obs.dtype != np.float32:
            raise AssertionError(f"Observation contract mismatch: {obs.shape}, {obs.dtype}; expected {(expected,)}")
        return obs

    def action_labels(self) -> list[str]:
        if self.mode == "stochastic":
            return ["Accept observed die", "Use one reroll token"]
        if self.mode == "shield":
            return [f"Roll {d}" for d in range(1, 7)] + [f"Roll {d} + request shield" for d in range(1, 7)]
        return [f"Choose die {d}" for d in range(1, 7)]

    def _opponent_greedy_die(self) -> int:
        scored = []
        for die in range(1, 7):
            next_pos, reward, _, _ = transition(self.opponent_position, die, self.board)
            progress = next_pos - self.opponent_position
            scored.append((reward, progress, -die, die))
        return max(scored)[3]

    def step(self, action: int) -> dict:
        if self.done:
            raise RuntimeError("Episode is finished. Reset the engine before stepping again.")
        action = int(action)
        if not 0 <= action < action_count(self.mode):
            raise ValueError(f"Action {action} outside [0, {action_count(self.mode)-1}]")

        before = self.position
        opponent_before = self.opponent_position
        observed_die = self.visible_die
        die_used: Optional[int] = None
        target: Optional[int] = None
        event = "normal"
        reward = -1.0
        resource_after = None

        if self.mode in ("deterministic", "dynamic", "competitive"):
            die_used = action + 1
            self.position, reward, event, target = transition(self.position, die_used, self.board)
        elif self.mode == "stochastic":
            if action == 1 and not self.reroll_available:
                reward, event = -10.0, "invalid_resource"
            else:
                if action == 1:
                    self.reroll_available = False
                    die_used = int(self.rng.integers(1, 7))
                else:
                    die_used = int(self.visible_die)
                self.position, reward, event, target = transition(self.position, die_used, self.board)
        elif self.mode == "shield":
            request_shield = action >= 6
            die_used = (action - 6 + 1) if request_shield else (action + 1)
            if request_shield and not self.shield_available:
                die_used = None
                reward, event = -10.0, "invalid_resource"
            else:
                if request_shield:
                    self.shield_available = False
                self.position, reward, event, target = transition(
                    self.position, die_used, self.board, shield=request_shield
                )
        else:
            raise RuntimeError("Unsupported mode")

        # In competitive mode, the player moves first. Player success has priority.
        if self.mode == "competitive" and event != "goal":
            opponent_die = self._opponent_greedy_die()
            self.opponent_position, _, opponent_event, _ = transition(
                self.opponent_position, opponent_die, self.board
            )
            if opponent_event == "goal":
                reward = -100.0
                event = "opponent_win"
                self.done = True
                self.outcome = "loss"

        self.moves += 1
        self.reward_total += float(reward)

        if event == "goal":
            self.done = True
            self.outcome = "win"
        elif self.moves >= self.horizon and not self.done:
            self.done = True
            self.outcome = "draw" if self.mode == "competitive" else "timeout"
            event = "timeout"

        if self.mode == "stochastic" and not self.done:
            self.visible_die = int(self.rng.integers(1, 7))
        resource_after = (
            int(self.reroll_available) if self.mode == "stochastic"
            else int(self.shield_available) if self.mode == "shield"
            else 1
        )
        record = {
            "move": self.moves,
            "action": action,
            "observed_die": observed_die,
            "die_used": die_used,
            "target": target,
            "event": event,
            "position_before": before,
            "position_after": self.position,
            "opponent_before": opponent_before,
            "opponent_after": self.opponent_position,
            "reward": float(reward),
            "resource_after": resource_after,
            "remaining_fraction": self.remaining_fraction,
            "outcome": self.outcome,
        }
        self.history.append(record)
        return record

    def summary(self) -> dict:
        return {
            "mode": self.mode,
            "board": self.size,
            "board_id": self.board.board_id,
            "moves": self.moves,
            "position": self.position,
            "opponent_position": self.opponent_position,
            "reward": self.reward_total,
            "outcome": self.outcome,
            "success": float(self.outcome == "win"),
            "timeout": float(self.outcome == "timeout"),
            "opponent_win": float(self.outcome == "loss"),
        }


def choose_greedy_action(engine: GameEngine) -> int:
    """Simple transparent one-step heuristic; not a trained policy."""
    board = engine.board
    if engine.mode == "stochastic":
        if engine.reroll_available:
            # Reroll only when the observed die overshoots or lands on an unshielded snake.
            _, _, event, _ = transition(engine.position, int(engine.visible_die), board)
            return 1 if event in ("invalid", "snake") else 0
        return 0
    candidates = []
    if engine.mode == "shield":
        for action in range(12):
            request = action >= 6
            die = action - 5 if request else action + 1
            shield = request and engine.shield_available
            if request and not engine.shield_available:
                candidates.append((-10.0, 0, -action, action))
                continue
            nxt, reward, _, _ = transition(engine.position, die, board, shield=shield)
            candidates.append((reward, nxt - engine.position, -action, action))
    else:
        for action in range(6):
            nxt, reward, _, _ = transition(engine.position, action + 1, board)
            candidates.append((reward, nxt - engine.position, -action, action))
    return max(candidates)[3]



def choose_bfs_action(engine: GameEngine) -> int:
    """Return the first die of a shortest-move BFS path on the current board.

    This planner optimizes move count only. It is a reference baseline, not a
    discounted-return-optimal policy and it does not model the competitive opponent.
    """
    path = shortest_path(engine.board, engine.position)
    if not path:
        return 0
    return int(path[0]) - 1

def choose_random_action(engine: GameEngine) -> int:
    return int(engine.rng.integers(0, action_count(engine.mode)))


def run_episode(engine: GameEngine, policy, max_steps: Optional[int] = None) -> tuple[dict, list[dict]]:
    limit = engine.horizon if max_steps is None else min(int(max_steps), engine.horizon)
    while not engine.done and engine.moves < limit:
        action = int(policy(engine.observation(), engine))
        engine.step(action)
    return engine.summary(), list(engine.history)
