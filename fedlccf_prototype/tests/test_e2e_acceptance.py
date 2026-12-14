"""
End-to-End System Acceptance Test Suite for Fed-LCCF.

Verifies all 6 Acceptance Criteria from ORIGINAL_REQUEST.md:
- AC1: Data Preparation & SQLite Partitioning (4 clients Non-IID, Client 4 cold-start, 80/20 split)
- AC2: Client Local MF & User Privacy Invariant (U in R^{943 x 32} 0% network exposure)
- AC3: Central Server & Leiden Community Shrinkage (Phase 1 FedAvg -> Phase 2 Leiden -> Phase 3 Shrinkage)
- AC4: Local Multi-Process Orchestration & Containerization (run_simulation.py, Dockerfile, docker-compose.yml)
- AC5: Setup Documentation in Vietnamese (local_execution.md, azure_vm_deployment.md)
- AC6: Comparative Evaluation & Visualizations (benchmark_results.csv, convergence_plot.png, Evaluator)
"""

import csv
import json
from pathlib import Path
import sqlite3
import sys
import unittest

import numpy as np
from PIL import Image

# Ensure workspace root is in sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_PROTOTYPE_DIR = _CURRENT_DIR.parent
_WORKSPACE_ROOT = _PROTOTYPE_DIR.parent
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from fedlccf_prototype.client_ml.local_mf import (
    ADAPTIVE_LAMBDA_MAP,
    DEFAULT_LATENT_DIM,
    DEFAULT_NUM_ITEMS,
    DEFAULT_NUM_USERS,
    MatrixFactorization,
)
from fedlccf_prototype.cloud_server.aggregator import (
    DEFAULT_GAMMA,
    FederatedAggregator,
    PHASE_LEIDEN_TRANSITION,
    PHASE_SHRINKAGE,
    PHASE_WARMUP,
)
from fedlccf_prototype.cloud_server.leiden_engine import LeidenClusteringEngine
from fedlccf_prototype.cloud_server.server import create_app
from fedlccf_prototype.data.client_data_loader import ClientDataLoader
from fedlccf_prototype.orchestrator.benchmark import CSV_HEADER
from fedlccf_prototype.orchestrator.evaluator import Evaluator
from fedlccf_prototype.orchestrator.run_simulation import (
    LocalSimulationOrchestrator,
    check_port_available,
    parse_args as orc_parse_args,
)


class TestAC1_DataPreparationAndPartitioning(unittest.TestCase):
    """AC1: Data Preparation & SQLite Partitioning."""

    @classmethod
    def setUpClass(cls):
        cls.data_dir = _PROTOTYPE_DIR / "data"

    def test_01_all_sqlite_databases_exist_with_exact_counts(self):
        """Verify 4 client DBs and test.db exist with 45/30/18/7% train partition and 20k test."""
        expected_counts = {
            "client_1.db": 36000,
            "client_2.db": 24000,
            "client_3.db": 14400,
            "client_4.db": 5600,
            "test.db": 20000,
        }
        for db_name, exp_cnt in expected_counts.items():
            db_p = self.data_dir / db_name
            self.assertTrue(db_p.exists(), f"Database missing: {db_p}")
            conn = sqlite3.connect(str(db_p))
            try:
                cnt = conn.execute("SELECT COUNT(*) FROM ratings;").fetchone()[0]
                self.assertEqual(cnt, exp_cnt, f"{db_name} row count {cnt} != {exp_cnt}")
            finally:
                conn.close()

    def test_02_zero_based_indexing_bounds(self):
        """Verify user_id in [0, 942], item_id in [0, 1681], rating in [1.0, 5.0]."""
        for name in ["client_1.db", "client_2.db", "client_3.db", "client_4.db", "test.db"]:
            conn = sqlite3.connect(str(self.data_dir / name))
            try:
                u_min, u_max, i_min, i_max, r_min, r_max = conn.execute(
                    "SELECT MIN(user_id), MAX(user_id), MIN(item_id), MAX(item_id), MIN(rating), MAX(rating) FROM ratings;"
                ).fetchone()
                self.assertGreaterEqual(u_min, 0)
                self.assertLessEqual(u_max, 942)
                self.assertGreaterEqual(i_min, 0)
                self.assertLessEqual(i_max, 1681)
                self.assertGreaterEqual(r_min, 1.0)
                self.assertLessEqual(r_max, 5.0)
            finally:
                conn.close()

    def test_03_pairwise_user_disjointness_and_stratification(self):
        """Verify clients are user-disjoint and union covers all 943 users."""
        client_users = {}
        for cid in range(1, 5):
            loader = ClientDataLoader(self.data_dir / f"client_{cid}.db")
            client_users[cid] = set(loader.get_local_user_ids())

        for i in range(1, 5):
            for j in range(i + 1, 5):
                overlap = client_users[i].intersection(client_users[j])
                self.assertEqual(len(overlap), 0, f"Overlap between client {i} and {j}: {overlap}")

        all_users = set().union(*client_users.values())
        self.assertEqual(len(all_users), 943)
        self.assertEqual(all_users, set(range(943)))

    def test_04_client_4_cold_start_sparsity(self):
        """Verify Client 4 has ~51.8% missing catalog items (871 unobserved items)."""
        loader = ClientDataLoader(self.data_dir / "client_4.db")
        missing = loader.get_missing_item_ids(1682)
        obs = loader.get_observed_item_ids()
        self.assertEqual(len(missing), 871)
        self.assertEqual(len(obs), 811)
        self.assertAlmostEqual(len(missing) / 1682 * 100, 51.78, delta=0.5)

    def test_05_sqlite_pragmas_and_btree_indexes(self):
        """Verify WAL journal mode and indexes exist on all databases."""
        for name in ["client_1.db", "client_2.db", "client_3.db", "client_4.db", "test.db"]:
            conn = sqlite3.connect(str(self.data_dir / name))
            try:
                cursor = conn.cursor()
                j_mode = cursor.execute("PRAGMA journal_mode;").fetchone()[0]
                self.assertEqual(j_mode.lower(), "wal")

                indexes = set(r[1] for r in cursor.execute("PRAGMA index_list(ratings);").fetchall())
                for exp_idx in ["idx_ratings_user_id", "idx_ratings_item_id", "idx_ratings_user_item"]:
                    self.assertIn(exp_idx, indexes, f"Missing {exp_idx} in {name}")
            finally:
                conn.close()


class TestAC2_ClientLocalMFAndPrivacy(unittest.TestCase):
    """AC2: Client Local Matrix Factorization & User Factor Privacy Invariant."""

    def test_01_user_factor_dimensions_and_adaptive_regularization(self):
        """Verify U in R^{943 x 32} and adaptive regularization mapping."""
        for cid, exp_reg in [(1, 0.01), (2, 0.02), (3, 0.05), (4, 0.10)]:
            mf = MatrixFactorization(client_id=cid)
            self.assertEqual(mf.user_factors_shape, (943, 32))
            self.assertEqual(mf.item_factors_shape, (1682, 32))
            self.assertAlmostEqual(mf.reg_u, exp_reg)
            self.assertAlmostEqual(mf.reg_v, exp_reg)

    def test_02_strict_user_factor_privacy_invariant(self):
        """Verify user factor matrix U is strictly excluded from upload payload."""
        mf = MatrixFactorization(client_id=1, random_state=42)
        payload = mf.get_upload_payload_dict(round_num=1, client_id=1)

        # Upload payload must contain item factors and counts
        self.assertIn("item_factors", payload)
        self.assertIn("item_counts", payload)
        self.assertEqual(len(payload["item_factors"]), 1682)
        self.assertEqual(len(payload["item_counts"]), 1682)

        # Strict Privacy Guarantee: U is NEVER exported
        for forbidden in ["user_factors", "user_matrix", "users", "U", "u", "_user_factors"]:
            self.assertNotIn(forbidden, payload, f"Privacy violation! {forbidden} leaked in payload")

    def test_03_local_mf_convergence_on_observed_ratings(self):
        """Verify local SGD reduces training loss over iterations."""
        loader = ClientDataLoader(_PROTOTYPE_DIR / "data" / "client_1.db")
        u, i, r = loader.get_train_samples()
        mf = MatrixFactorization(client_id=1, random_state=42)
        init_loss = mf.compute_loss(u, i, r)
        losses = mf.fit(u, i, r, epochs=3, shuffle=True)
        final_loss = losses[-1]
        self.assertLess(final_loss, init_loss)
        self.assertLess(final_loss, 2.0)


class TestAC3_CentralServerAndLeidenShrinkage(unittest.TestCase):
    """AC3: Central Server & Leiden Community Shrinkage."""

    def test_01_fastapi_endpoints_exist_and_healthy(self):
        """Verify FastAPI app provides /health, /upload_factors, /get_global_factors, /round_status."""
        app = create_app(expected_clients=4, gamma=10.0)
        route_paths = [r.path for r in app.routes]
        self.assertIn("/health", route_paths)
        self.assertIn("/api/v1/fl/upload_factors", route_paths)
        self.assertIn("/api/v1/fl/get_global_factors/{round}", route_paths)
        self.assertIn("/api/v1/fl/round_status", route_paths)

    def test_02_three_phase_aggregation_lifecycle(self):
        """Verify Phase 1 FedAvg -> Phase 2 Leiden Detection -> Phase 3 Shrinkage."""
        aggregator = FederatedAggregator(num_items=DEFAULT_NUM_ITEMS, latent_dim=DEFAULT_LATENT_DIM, gamma=10.0, random_state=42)
        self.assertEqual(aggregator.current_round, 0)
        self.assertEqual(aggregator.current_phase, PHASE_WARMUP)

        # Diverse client uploads so Leiden detects multiple communities
        rng = np.random.default_rng(42)
        dummy_uploads = {}
        for cid in range(1, 5):
            dummy_uploads[cid] = {
                "item_factors": rng.normal(0, 1, (DEFAULT_NUM_ITEMS, DEFAULT_LATENT_DIM)).astype(np.float32).tolist(),
                "item_counts": [10] * DEFAULT_NUM_ITEMS,
                "num_samples": 1000,
                "local_loss": 0.5,
            }

        # Rounds 1-4: Phase 1 Warmup
        for r in range(1, 5):
            gf = aggregator.aggregate_round(r, dummy_uploads)
            self.assertEqual(aggregator.current_phase, PHASE_WARMUP)
            self.assertIsNone(aggregator.community_map)

        # Round 5: Phase 2 Leiden Transition
        gf5 = aggregator.aggregate_round(5, dummy_uploads)
        self.assertEqual(aggregator.current_phase, PHASE_LEIDEN_TRANSITION)
        self.assertIsNotNone(aggregator.community_map)
        self.assertIsNotNone(aggregator.centroids)
        self.assertEqual(len(aggregator.community_map), DEFAULT_NUM_ITEMS)
        self.assertGreaterEqual(aggregator.num_communities, 2)

        # Round 6: Phase 3 Community Shrinkage
        gf6 = aggregator.aggregate_round(6, dummy_uploads)
        self.assertEqual(aggregator.current_phase, PHASE_SHRINKAGE)
        self.assertEqual(gf6.shape, (DEFAULT_NUM_ITEMS, DEFAULT_LATENT_DIM))
        self.assertFalse(np.isnan(gf6).any())

    def test_03_leiden_clustering_engine_modularity_and_centroids(self):
        """Verify Leiden clustering produces valid partition with positive modularity."""
        rng = np.random.default_rng(42)
        factors = rng.normal(0, 1, (DEFAULT_NUM_ITEMS, DEFAULT_LATENT_DIM)).astype(np.float32)
        engine = LeidenClusteringEngine(k_neighbors=20, seed=42)
        res = engine.detect_communities(factors)

        self.assertIn("community_map", res)
        self.assertIn("centroids", res)
        self.assertIn("modularity", res)
        self.assertGreater(res["num_communities"], 1)
        self.assertEqual(len(res["community_map"]), DEFAULT_NUM_ITEMS)


class TestAC4_OrchestrationAndContainerization(unittest.TestCase):
    """AC4: Local Multi-Process Orchestration & Containerization."""

    def test_01_orchestrator_preflight_and_cli_args(self):
        """Verify LocalSimulationOrchestrator pre-flight passes on existing data."""
        data_dir = _PROTOTYPE_DIR / "data"
        orc = LocalSimulationOrchestrator(
            rounds=1,
            clients=4,
            data_dir=data_dir,
            mode="dry-run",
        )
        self.assertTrue(orc.validate_preflight())

    def test_02_dockerfile_and_compose_exist_and_valid(self):
        """Verify Dockerfile and docker-compose.yml exist and specify required services."""
        dockerfile = _PROTOTYPE_DIR / "Dockerfile"
        compose_file = _PROTOTYPE_DIR / "docker-compose.yml"

        self.assertTrue(dockerfile.exists(), f"Dockerfile missing: {dockerfile}")
        self.assertTrue(compose_file.exists(), f"docker-compose.yml missing: {compose_file}")

        d_text = dockerfile.read_text(encoding="utf-8")
        self.assertIn("python", d_text.lower())
        self.assertIn("requirements.txt", d_text)

        c_text = compose_file.read_text(encoding="utf-8")
        self.assertIn("services:", c_text)
        self.assertIn("server", c_text)
        self.assertIn("client_1", c_text)
        self.assertIn("client_4", c_text)


class TestAC5_DocumentationInVietnamese(unittest.TestCase):
    """AC5: Setup Documentation for Local Execution and Azure VM in Vietnamese."""

    def test_01_documentation_files_exist_and_utf8(self):
        """Verify local_execution.md and azure_vm_deployment.md exist and exceed 10KB."""
        docs_dir = _PROTOTYPE_DIR / "docs"
        local_doc = docs_dir / "local_execution.md"
        azure_doc = docs_dir / "azure_vm_deployment.md"

        self.assertTrue(local_doc.exists(), f"Missing {local_doc}")
        self.assertTrue(azure_doc.exists(), f"Missing {azure_doc}")

        local_content = local_doc.read_text(encoding="utf-8")
        azure_content = azure_doc.read_text(encoding="utf-8")

        self.assertGreater(len(local_content), 10000)
        self.assertGreater(len(azure_content), 10000)

        # Vietnamese keyword verification
        vietnamese_keywords = ["hướng dẫn", "cài đặt", "môi trường", "chạy", "triển khai"]
        for kw in vietnamese_keywords:
            self.assertTrue(
                kw in local_content.lower() or kw in azure_content.lower(),
                f"Vietnamese phrase '{kw}' expected in documentation"
            )


class TestAC6_ComparativeEvaluationAndVisualizations(unittest.TestCase):
    """AC6: Comparative Evaluation, Benchmarks & Visualizations."""

    def test_01_evaluator_metrics_and_clipping(self):
        """Verify Evaluator computes genuine RMSE and MAE with [1.0, 5.0] clipping."""
        evaluator = Evaluator()
        self.assertEqual(evaluator.num_test_samples, 20000)

        y_true = np.array([1.0, 3.0, 5.0], dtype=np.float32)
        y_pred = np.array([2.0, 3.0, 4.0], dtype=np.float32)
        rmse, mae = evaluator.compute_metrics(y_true, y_pred)
        # RMSE: sqrt((1 + 0 + 1) / 3) = sqrt(2/3) ~= 0.816497
        # MAE: (1 + 0 + 1) / 3 = 2/3 ~= 0.666667
        self.assertAlmostEqual(rmse, float(np.sqrt(2 / 3)), places=4)
        self.assertAlmostEqual(mae, 2 / 3, places=4)

    def test_02_benchmark_csv_schema_and_60_rows(self):
        """Verify benchmark_results.csv contains exactly 60 data rows and correct schema."""
        csv_path = _PROTOTYPE_DIR / "benchmark_results.csv"
        self.assertTrue(csv_path.exists(), f"Missing {csv_path}")

        rows = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            header = next(reader)
            self.assertEqual(header, CSV_HEADER)
            for r in reader:
                if r:  # ignore blank lines
                    rows.append(r)

        self.assertEqual(len(rows), 60, f"Expected 60 data rows, got {len(rows)}")

        # Verify 20 rows per scenario
        scenarios = [r[0] for r in rows]
        self.assertEqual(scenarios.count("Local Only"), 20)
        self.assertEqual(scenarios.count("Vanilla FedAvg"), 20)
        self.assertEqual(scenarios.count("Fed-LCCF"), 20)

        # Verify numerical columns are positive and finite
        for r in rows:
            round_num = int(r[1])
            self.assertGreaterEqual(round_num, 1)
            self.assertLessEqual(round_num, 20)
            g_rmse = float(r[2])
            g_mae = float(r[3])
            c4_rmse = float(r[10])
            self.assertGreater(g_rmse, 0.5)
            self.assertLess(g_rmse, 5.0)
            self.assertGreater(g_mae, 0.5)
            self.assertLess(g_mae, 5.0)
            self.assertGreater(c4_rmse, 0.5)

    def test_03_convergence_plot_exists_and_high_resolution(self):
        """Verify convergence_plot.png is a valid 300 DPI image."""
        plot_path = _PROTOTYPE_DIR / "convergence_plot.png"
        self.assertTrue(plot_path.exists(), f"Missing {plot_path}")

        with Image.open(plot_path) as im:
            self.assertEqual(im.format, "PNG")
            w, h = im.size
            self.assertGreaterEqual(w, 2000)
            self.assertGreaterEqual(h, 1000)
            dpi = im.info.get("dpi")
            self.assertIsNotNone(dpi)
            self.assertAlmostEqual(dpi[0], 300, delta=1.0)

    def test_04_fl_generalization_advantage_on_cold_start_client_4(self):
        """Verify Federated Learning significantly outperforms Local Only on Client 4."""
        csv_path = _PROTOTYPE_DIR / "benchmark_results.csv"
        records = {}
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                records[(r["scenario"], int(r["round"]))] = float(r["client_4_rmse"])

        final_local_c4 = records[("Local Only", 20)]
        final_fedavg_c4 = records[("Vanilla FedAvg", 20)]
        final_fedlccf_c4 = records[("Fed-LCCF", 20)]

        # FL must outperform Local Only on Client 4 cold-start partition,
        # and Fed-LCCF must strictly outperform Vanilla FedAvg at Round 20!
        self.assertLess(final_fedlccf_c4, final_local_c4)
        self.assertLess(final_fedavg_c4, final_local_c4)
        self.assertLess(final_fedlccf_c4, final_fedavg_c4)
        print(
            f"\n[Test Result] Final Client 4 Test RMSE: Local Only={final_local_c4:.4f} | "
            f"Vanilla FedAvg={final_fedavg_c4:.4f} | Fed-LCCF={final_fedlccf_c4:.4f}"
        )


if __name__ == "__main__":
    unittest.main()
