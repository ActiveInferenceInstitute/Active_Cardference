"""Checks for the Cardference archival learning receipt."""

import json
import unittest

from scripts.archived_learning_diagnostics import OUTPUT, ROOT, build_receipt, summarize_shard


class ArchivedLearningDiagnosticsTests(unittest.TestCase):
    def test_zero_seat_mean_does_not_imply_exact_payoff_tie(self) -> None:
        shard = {
            "checkpoint_payoff_axes": [
                "training_seed",
                "training_episodes",
                "learner",
                "focal_seat",
            ],
            "learner_order": ["gnn-learn-a", "gnn-learn-ab"],
            "config": {
                "game": "kuhn",
                "players": 2,
                "training_seeds": [1],
                "checkpoints": [64],
                "deals": 1,
            },
            "configurations": [
                {
                    "game": "kuhn",
                    "players": 2,
                    "training": [{"training_seed": 1}],
                    "blocks": [
                        {
                            "deal_key": 1,
                            "fixed": [0.0, 0.0],
                            "checkpoint_payoffs": [[[[2.0, -2.0], [0.0, 0.0]]]],
                        }
                    ],
                }
            ],
        }

        result, hanabi_seeds = summarize_shard(shard)

        self.assertEqual(result["a_only_mean_delta"], 0)
        self.assertEqual(result["exact_fixed_payoff_vectors"], 0)
        self.assertEqual(hanabi_seeds, [])

    def test_retained_learning_archive_has_exact_ties_and_heterogeneous_deals(self) -> None:
        receipt = build_receipt(ROOT)
        self.assertEqual(
            (ROOT / OUTPUT).read_text(encoding="utf-8"),
            json.dumps(receipt, indent=2, allow_nan=False) + "\n",
        )
        a_only = receipt["a_only"]
        hanabi = receipt["hanabi_three_seat"]
        self.assertEqual(len(a_only["configurations"]), 15)
        self.assertEqual(a_only["zero_mean_configurations"], 11)
        self.assertEqual(a_only["exact_fixed_payoff_configurations"], 11)
        self.assertEqual(a_only["seed_deal_blocks_per_configuration"], 96)
        self.assertEqual(hanabi["deals_per_seed"], 32)
        self.assertEqual([row["negative_deals"] for row in hanabi["seeds"]], [3, 4, 7])
        self.assertAlmostEqual(hanabi["seeds"][2]["mean_delta_team_points"], 1.3229166667)
