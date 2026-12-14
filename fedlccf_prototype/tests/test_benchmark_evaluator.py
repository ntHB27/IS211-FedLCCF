"""
Unit & Integration Tests for Evaluator and BenchmarkRunner Subsystems.
"""

import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

# Ensure workspace root is in sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_PROTOTYPE_DIR = _CURRENT_DIR.parent
_WORKSPACE_ROOT = _PROTOTYPE_DIR.parent

from fedlccf_prototype.client_ml.local_mf import (
    DEFAULT_LATENT_DIM,
    DEFAULT_NUM_ITEMS,
    DEFAULT_NUM_USERS,
    MatrixFactorization,
)
from fedlccf_prototype.orchestrator.benchmark import (
    CSV_HEADER,
    BenchmarkRunner,
    parse_args as benchmark_parse_args,
)
from fedlccf_prototype.orchestrator.evaluator import Evaluator


class TestEvaluator(unittest.TestCase):
    """Test suite for Evaluator class."""

    @classmethod
    def setUpClass(cls):
        cls.data_dir = _PROTOTYPE_DIR / "data"
        cls.evaluator = Evaluator(
            test_db_path=cls.data_dir / "test.db",
            data_dir=cls.data_dir,
        )

    def test_01_evaluator_initialization_and_partition_counts(self):
        """Verify Evaluator loads 20,000 test ratings and partitions across 4 clients."""
        self.assertEqual(self.evaluator.num_test_samples, 20000)
        self.assertEqual(len(self.evaluator.test_users), 20000)
        self.assertEqual(len(self.evaluator.test_items), 20000)
        self.assertEqual(len(self.evaluator.test_ratings), 20000)

        expected_test_counts = {1: 9000, 2: 6004, 3: 3595, 4: 1401}
        for cid, exp_cnt in expected_test_counts.items():
            self.assertEqual(
                len(self.evaluator.client_test_indices[cid]),
                exp_cnt,
                f"Client {cid} test sample count mismatch",
            )
            self.assertGreater(len(self.evaluator.client_users[cid]), 0)

    def test_02_metrics_calculations_and_edge_cases(self):
        """Verify compute_rmse and compute_mae on edge cases."""
        # Exact match (zero error)
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        rmse, mae = self.evaluator.compute_metrics(y_true, y_pred)
        self.assertEqual(rmse, 0.0)
        self.assertEqual(mae, 0.0)

        # Empty array
        self.assertEqual(self.evaluator.compute_rmse(np.array([]), np.array([])), 0.0)
        self.assertEqual(self.evaluator.compute_mae(np.array([]), np.array([])), 0.0)

        # Constant error of 1.0
        y_pred_err = y_true + 1.0
        rmse, mae = self.evaluator.compute_metrics(y_true, y_pred_err)
        self.assertAlmostEqual(rmse, 1.0)
        self.assertAlmostEqual(mae, 1.0)

    def test_03_prediction_clipping_bounds(self):
        """Verify predictions are strictly clipped to [1.0, 5.0]."""
        u_fac = np.full((DEFAULT_NUM_USERS, DEFAULT_LATENT_DIM), 10.0, dtype=np.float32)
        v_fac = np.full((DEFAULT_NUM_ITEMS, DEFAULT_LATENT_DIM), 10.0, dtype=np.float32)

        preds = self.evaluator.predict_client_partition(
            client_id=1,
            user_factors=u_fac,
            item_factors=v_fac,
            fallback_mode="strict_dot",
        )
        self.assertLessEqual(np.max(preds), 5.0)
        self.assertGreaterEqual(np.min(preds), 1.0)

    def test_04_fallback_modes_unobserved_items(self):
        """Verify fallback behavior for unobserved items."""
        u_fac = np.zeros((DEFAULT_NUM_USERS, DEFAULT_LATENT_DIM), dtype=np.float32)
        v_fac = np.zeros((DEFAULT_NUM_ITEMS, DEFAULT_LATENT_DIM), dtype=np.float32)

        # Item or mean fallback on zero factor vectors
        preds = self.evaluator.predict_client_partition(
            client_id=4,
            user_factors=u_fac,
            item_factors=v_fac,
            fallback_mode="item_or_mean",
        )
        c4_mean = self.evaluator.client_mean_ratings[4]
        self.assertTrue(np.allclose(preds, c4_mean))

    def test_05_evaluate_models_output_schema(self):
        """Verify evaluate_models returns complete dictionary with all expected keys."""
        models = {cid: MatrixFactorization(client_id=cid, random_state=42 + cid) for cid in range(1, 5)}
        results = self.evaluator.evaluate_models(models, is_local_only=True)

        expected_keys = [
            "global_rmse", "global_mae",
            "client_1_rmse", "client_1_mae",
            "client_2_rmse", "client_2_mae",
            "client_3_rmse", "client_3_mae",
            "client_4_rmse", "client_4_mae",
        ]
        for k in expected_keys:
            self.assertIn(k, results)
            self.assertIsInstance(results[k], float)
            self.assertGreater(results[k], 0.0)


class TestBenchmarkRunner(unittest.TestCase):
    """Test suite for BenchmarkRunner class."""

    def test_01_cli_argument_parsing(self):
        """Verify CLI flag parsing for benchmark."""
        args = benchmark_parse_args([
            "--rounds", "5",
            "--epochs", "2",
            "--lr", "0.02",
            "--latent-dim", "16",
            "--gamma", "5.0",
            "--seed", "123",
            "--skip-plot",
            "--plot-only",
        ])
        self.assertEqual(args.rounds, 5)
        self.assertEqual(args.epochs, 2)
        self.assertEqual(args.lr, 0.02)
        self.assertEqual(args.latent_dim, 16)
        self.assertEqual(args.gamma, 5.0)
        self.assertEqual(args.seed, 123)
        self.assertTrue(args.skip_plot)
        self.assertTrue(args.plot_only)

    def test_02_csv_export_and_plot_rendering(self):
        """Verify save_csv and plot_convergence generate valid artifacts."""
        dummy_records = []
        for scen in ["Local Only", "Vanilla FedAvg", "Fed-LCCF"]:
            for r in range(1, 21):
                dummy_records.append({
                    "scenario": scen,
                    "round": r,
                    "global_rmse": 2.0 - (r * 0.05),
                    "global_mae": 1.5 - (r * 0.04),
                    "client_1_rmse": 1.9 - (r * 0.05),
                    "client_1_mae": 1.4 - (r * 0.04),
                    "client_2_rmse": 2.0 - (r * 0.05),
                    "client_2_mae": 1.5 - (r * 0.04),
                    "client_3_rmse": 2.1 - (r * 0.05),
                    "client_3_mae": 1.6 - (r * 0.04),
                    "client_4_rmse": 2.2 - (r * 0.05),
                    "client_4_mae": 1.7 - (r * 0.04),
                    "runtime_seconds": 0.5,
                })

        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "test_results.csv"
            plot_path = Path(td) / "test_plot.png"

            runner = BenchmarkRunner(rounds=1, epochs_per_round=1)
            runner.save_csv(dummy_records, csv_path)

            self.assertTrue(csv_path.exists())
            with open(csv_path, "r", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader)
                self.assertEqual(header, CSV_HEADER)
                rows = list(reader)
                self.assertEqual(len(rows), 60)

            # Test plot generation
            runner.plot_convergence(dummy_records, plot_path)
            self.assertTrue(plot_path.exists())
            with Image.open(plot_path) as im:
                self.assertEqual(im.format, "PNG")
                dpi = im.info.get("dpi")
                self.assertIsNotNone(dpi)
                self.assertAlmostEqual(dpi[0], 300, delta=1.0)

            # Test plot_from_csv classmethod
            plot_path2 = Path(td) / "test_plot2.png"
            BenchmarkRunner.plot_from_csv(csv_path, plot_path2)
            self.assertTrue(plot_path2.exists())


if __name__ == "__main__":
    unittest.main()
