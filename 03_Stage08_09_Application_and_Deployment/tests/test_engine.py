from __future__ import annotations

import unittest

from dicemind_app.engine import (
    MODES, GameEngine, action_count, choose_bfs_action, fixed_board, generate_demo_dynamic_board,
    observation_size, run_episode, shortest_path, transition,
)


class CoreRulesTests(unittest.TestCase):
    def test_bfs_reference_paths_match_project_spec(self):
        expected = {30: [2, 4, 5], 50: [2, 5, 6, 4], 100: [3, 5, 5, 3, 5, 3, 6, 6]}
        for size, dice in expected.items():
            self.assertEqual(shortest_path(fixed_board(size)), dice)

    def test_normal_ladder_snake_overshoot_and_goal_rewards(self):
        board = fixed_board(30)
        self.assertEqual(transition(1, 1, board)[:3], (2, -1.0, "normal"))
        self.assertEqual(transition(1, 2, board)[:3], (12, 20.0, "ladder"))
        self.assertEqual(transition(8, 6, board)[:3], (5, -20.0, "snake"))
        self.assertEqual(transition(28, 6, board)[:3], (28, -10.0, "invalid"))
        self.assertEqual(transition(28, 2, board)[:3], (30, 100.0, "goal"))

    def test_shield_blocks_snake_and_keeps_normal_reward(self):
        board = fixed_board(30)
        self.assertEqual(transition(12, 2, board, shield=True)[:3], (14, -1.0, "shield_block"))


class EnvironmentContractTests(unittest.TestCase):
    def test_observation_and_action_contracts_for_all_models(self):
        for mode in MODES:
            for size in (30, 50, 100):
                env = GameEngine(size=size, mode=mode, seed=7)
                self.assertEqual(env.observation().shape, (observation_size(mode, size),))
                self.assertEqual(env.observation().dtype.name, "float32")
                self.assertEqual(action_count(mode), len(env.action_labels()))

    def test_stochastic_reroll_token_is_consumed_once(self):
        env = GameEngine(size=30, mode="stochastic", seed=2)
        env.step(1)
        self.assertFalse(env.reroll_available)
        old_position = env.position
        record = env.step(1)
        self.assertEqual(record["event"], "invalid_resource")
        self.assertEqual(record["reward"], -10.0)
        self.assertEqual(env.position, old_position)

    def test_shield_resource_consumed_even_when_not_needed(self):
        env = GameEngine(size=30, mode="shield", seed=2)
        env.step(6)  # Request shield with die 1 on a normal square.
        self.assertFalse(env.shield_available)
        old_position = env.position
        record = env.step(6)
        self.assertEqual(record["event"], "invalid_resource")
        self.assertEqual(record["reward"], -10.0)
        self.assertEqual(env.position, old_position)

    def test_shielded_snake_landing_stays_on_head(self):
        env = GameEngine(size=30, mode="shield", seed=2)
        env.position = 12
        record = env.step(7)  # die 2 + shield => snake at 14 is blocked
        self.assertEqual(env.position, 14)
        self.assertEqual(record["event"], "shield_block")
        self.assertEqual(record["reward"], -1.0)
        self.assertFalse(env.shield_available)

    def test_competitive_player_success_has_priority(self):
        env = GameEngine(size=30, mode="competitive", seed=2)
        env.position = 28
        env.opponent_position = 1
        record = env.step(1)  # player reaches 30 before opponent turn
        self.assertEqual(env.outcome, "win")
        self.assertEqual(record["event"], "goal")
        self.assertEqual(env.opponent_position, 1)

    def test_competitive_opponent_goal_ends_episode_as_loss(self):
        env = GameEngine(size=30, mode="competitive", seed=2)
        env.position = 1
        env.opponent_position = 28
        record = env.step(0)
        self.assertEqual(env.outcome, "loss")
        self.assertEqual(record["event"], "opponent_win")
        self.assertEqual(record["reward"], -100.0)

    def test_dynamic_demo_board_is_reproducible_and_reachable(self):
        for size in (30, 50, 100):
            a = generate_demo_dynamic_board(size, 2026)
            b = generate_demo_dynamic_board(size, 2026)
            self.assertEqual(a.snakes, b.snakes)
            self.assertEqual(a.ladders, b.ladders)
            for start in range(1, size + 1):
                self.assertIsNotNone(shortest_path(a, start))

    def test_bfs_baseline_reaches_reference_goal_in_minimum_moves(self):
        env = GameEngine(size=30, mode="deterministic", seed=11)
        while not env.done:
            env.step(choose_bfs_action(env))
        self.assertEqual(env.outcome, "win")
        self.assertEqual(env.moves, 3)

    def test_episode_runner_respects_horizon(self):
        for mode in MODES:
            env = GameEngine(size=30, mode=mode, seed=19)
            summary, history = run_episode(env, lambda obs, e: 0)
            self.assertLessEqual(summary["moves"], 60)
            self.assertEqual(summary["moves"], len(history))
            self.assertTrue(env.done)


if __name__ == "__main__":
    unittest.main(verbosity=2)
