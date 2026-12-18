import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src import algorithm
from src.types import HPRLP_parameters


class AndersonConstructionTests(unittest.TestCase):
    def test_memory_five_uses_four_nonzero_difference_directions(self):
        # History: a zero base followed by the four standard basis vectors.
        # With g = -w, the four differences span the current residual, so
        # the regularized least-squares fit is exact and alpha = -w_current.
        history = [
            (
                torch.zeros(4),
                torch.zeros(1),
                torch.zeros(4),
                0.0,
            )
        ]
        for index in range(4):
            x = torch.zeros(4)
            x[index] = 1.0
            history.append((x, torch.zeros(1), -x, float(index + 1)))

        current_x = torch.tensor([1.0, 2.0, 3.0, 4.0])
        mixed = algorithm.anderson_mix(
            current_x=current_x,
            current_y=torch.zeros(1),
            current_g=-current_x,
            history=history,
            memory=5,
            damping=1.0,
            regularization=1e-12,
        )

        self.assertIsNotNone(mixed)
        candidate_x, _, alpha = mixed
        self.assertEqual(alpha.shape, (4,))
        torch.testing.assert_close(alpha, -current_x, atol=1e-9, rtol=0.0)
        torch.testing.assert_close(
            candidate_x, torch.zeros_like(current_x), atol=1e-9, rtol=0.0
        )

    def test_fewer_than_m_true_history_points_does_not_form_candidate(self):
        history = [
            (torch.zeros(2), torch.zeros(1), torch.zeros(2), 0.0)
            for _ in range(4)
        ]
        self.assertIsNone(
            algorithm.anderson_mix(
                torch.ones(2),
                torch.zeros(1),
                torch.ones(2),
                history,
                memory=5,
                damping=1.0,
                regularization=1e-8,
            )
        )

    def test_candidate_is_accepted_only_with_smaller_true_residual(self):
        ws = SimpleNamespace(
            x_bar=torch.tensor([0.0]),
            y_bar=torch.zeros(1),
        )
        history = [
            (torch.zeros(1), torch.zeros(1), torch.zeros(1), 0.0)
            for _ in range(5)
        ]

        def fake_map(_ws, x, _y):
            if float(x.item()) == 0.0:
                return torch.tensor([2.5]), torch.zeros(1), 4.0
            return torch.tensor([3.5]), torch.zeros(1), 2.0

        with (
            patch.object(algorithm, "evaluate_base_map", side_effect=fake_map) as base_map,
            patch.object(
                algorithm,
                "anderson_mix",
                return_value=(torch.tensor([1.0]), torch.zeros(1), torch.tensor([0.5])),
            ),
        ):
            chosen_x, _, name, residuals, map_calls = (
                algorithm.anderson_restart_candidate(
                    ws, history, memory=5, damping=1.0, regularization=1e-8
                )
            )

        torch.testing.assert_close(chosen_x, torch.tensor([1.0]))
        self.assertEqual(name, "anderson")
        self.assertEqual(map_calls, 2)
        self.assertEqual(base_map.call_count, 2)
        self.assertEqual(residuals["halpern"], 4.0)
        self.assertEqual(residuals["anderson"], 2.0)
        self.assertEqual(set(residuals), {"halpern", "anderson"})

    def test_candidate_is_rejected_when_true_residual_worsens(self):
        ws = SimpleNamespace(
            x_bar=torch.tensor([0.0]),
            y_bar=torch.zeros(1),
        )
        history = [
            (torch.zeros(1), torch.zeros(1), torch.zeros(1), 0.0)
            for _ in range(5)
        ]

        def fake_map(_ws, x, _y):
            if float(x.item()) == 0.0:
                return torch.tensor([2.5]), torch.zeros(1), 2.0
            return torch.tensor([3.5]), torch.zeros(1), 4.0

        with (
            patch.object(algorithm, "evaluate_base_map", side_effect=fake_map),
            patch.object(
                algorithm,
                "anderson_mix",
                return_value=(torch.tensor([1.0]), torch.zeros(1), torch.tensor([0.5])),
            ),
        ):
            chosen_x, _, name, _, map_calls = algorithm.anderson_restart_candidate(
                ws, history, memory=5, damping=1.0, regularization=1e-8
            )

        torch.testing.assert_close(chosen_x, torch.tensor([0.0]))
        self.assertEqual(name, "halpern")
        self.assertEqual(map_calls, 2)

    def test_warmup_counts_only_the_current_anchor_mapping(self):
        ws = SimpleNamespace(
            x_bar=torch.tensor([0.0]),
            y_bar=torch.zeros(1),
        )
        history = [
            (torch.zeros(1), torch.zeros(1), torch.zeros(1), 0.0)
            for _ in range(4)
        ]

        def fake_map(_ws, _x, _y):
            return torch.tensor([1.0]), torch.zeros(1), 3.0

        with patch.object(
            algorithm, "evaluate_base_map", side_effect=fake_map
        ) as base_map:
            chosen_x, _, name, residuals, map_calls = (
                algorithm.anderson_restart_candidate(
                    ws, history, memory=5, damping=1.0, regularization=1e-8
                )
            )

        torch.testing.assert_close(chosen_x, torch.tensor([0.0]))
        self.assertEqual(name, "halpern")
        self.assertEqual(map_calls, 1)
        self.assertEqual(base_map.call_count, 1)
        self.assertNotIn("anderson", residuals)

    def test_default_memory_is_five(self):
        self.assertEqual(HPRLP_parameters().anderson_memory, 5)


if __name__ == "__main__":
    unittest.main()
