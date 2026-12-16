"""Tests for the image-agnostic next-action API and offline return calculation."""

import unittest

import numpy as np
from sem_defect_hunt.v6.rl import decision_state, load_policy, next_action
from sem_defect_hunt.v6.train_rl import q_fit, rollout, terminal


class RLTests(unittest.TestCase):
    def test_backward_bellman_value(self):
        # Action order is scan, diverse, revisit, accept, abstain.
        # At the terminal state acceptance is worth 1. An additional scan
        # should therefore have value 0.96 with the given per-step cost.
        transitions = {
            0: np.array([[700, 3, 1.0, 0, 0], [700, 4, -0.25, 0, 0]]).T,
            1: np.array(
                [[1100, 0, 0.0, 700, 24], [1100, 3, -1.0, 0, 0], [1100, 4, -0.25, 0, 0]]
            ).T,
        }
        policy = q_fit(transitions, 0.04, 0, 0.95)
        self.assertAlmostEqual(policy["q"]["1100"][0], 0.96)
        self.assertIsNone(policy["q"]["1100"][1])
        self.assertEqual(
            next_action([0.1, 0.1], [0.15, None], policy=policy), ("scan", 1)
        )

    def test_no_hidden_details_and_no_repeated_tiles(self):
        obs = {
            "priorities": [0.75, 0.8, 0.9],
            "scores": [0.1, 0.8, 0.95],
            "peaks": [[10, 10], [30, 44], [100, 50]],
            "tiles": [[0, 0], [20, 25], [80, 40]],
            "cut": 0.9,
        }
        policy = {"q": {}, "fallback_cutoff": 0.9}
        a = rollout(obs, "rl", policy)
        obs.update(scores=[1.0, 0.95, 0.95], peaks=[[300, 10], [200, 20], [100, 50]])
        b = rollout(obs, "rl", policy)
        self.assertEqual(a["path"], [2])
        self.assertEqual(b["path"], a["path"])
        self.assertEqual(b["pick"], 2)
        obs.update(scores=[0.15, 0.35, 0.5])
        c = rollout(obs, "rl", policy)
        self.assertIsNone(c["pick"])
        self.assertEqual(len(set(c["path"])), 3)

    def test_geometry_invariance_and_revisit(self):
        weights = [0.8, 0.7, 0.5]
        scores = [0.8, None, None]
        anchors = [(0, 0), (400, 200), (50, 30)]
        peaks = [(100, 90), None, None]
        state, options = decision_state(weights, scores, anchors, peaks)
        self.assertEqual(options["revisit"], 2)
        self.assertEqual(options["scan"], 1)
        shifted = [(x + 500, y - 60) for x, y in anchors]
        self.assertEqual(
            (state, options),
            decision_state(weights, scores, shifted, [(600, 30), None, None]),
        )

    def test_masked_actions_and_terminal_rewards(self):
        # A visit can only choose actions valid for the current observation.
        q = {"q": {"100": [8.0, 9.0, 7.0, -1.0, 0.5]}, "fallback_cutoff": 0.9}
        self.assertEqual(next_action([0.3], [0.1], policy=q), ("abstain", None))
        self.assertEqual(terminal(False, False, False), 1.0)
        self.assertEqual(terminal(False, True, True), -1.0)
        self.assertEqual(terminal(False, True, False), -0.25)
        self.assertEqual(terminal(True, True, True), 1.0)

    def test_saved_policy_and_bad_scores(self):
        policy = load_policy()
        self.assertGreater(policy["training_transitions"], 0)
        self.assertEqual(next_action(np.array([0.5, 0.75]), [None, None]), ("scan", 1))
        for args in [
            ([], []),
            ([0.8], [np.nan]),
            ([0.9], [None, None]),
            ([1.1], [0.3]),
        ]:
            with self.assertRaises(ValueError):
                next_action(*args)
