"""
Fed-LCCF Comparative Benchmark & Evaluation Engine.

Executes and evaluates the 3 experimental scenarios across 20 communication rounds:
1. Scenario 1: Local Only
   - 4 clients train independently on their local SQLite partitions for 20 rounds.
   - Zero communication, zero factor sharing, zero server aggregation.
2. Scenario 2: Vanilla FedAvg
   - 4 clients participate in Federated Learning for 20 rounds starting from
     synchronized Round 0 seed factors V^(0).
   - Standard count-weighted FedAvg aggregation across all 20 rounds (gamma=0.0, no Leiden).
3. Scenario 3: Fed-LCCF
   - 4 clients participate in Federated Learning for 20 rounds starting from V^(0).
   - Rounds 1–5: Vanilla FedAvg warmup for latent space alignment.
   - Post-Round 5: Mean-centered Leiden community detection on item factors (k=20).
   - Rounds 6–20: Non-compounding Empirical Bayes Community Shrinkage + count-normalized
     on-device centroid anchoring + private user-community personalization + Sparse Uploads.

Outputs:
- fedlccf_prototype/benchmark_results.csv: 60 data rows (3 scenarios x 20 rounds).
- fedlccf_prototype/ablation_summary.json: Cold-start RMSE, bandwidth & DP ablation telemetry.
- fedlccf_prototype/convergence_plot.png: high-resolution 300 DPI publication figure.
"""

import argparse
import csv
import gzip
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Union

# Set headless matplotlib backend before importing pyplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure prototype root is in sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_PROTOTYPE_DIR = _CURRENT_DIR.parent
_WORKSPACE_ROOT = _PROTOTYPE_DIR.parent
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from fedlccf_prototype.client_ml.local_mf import (
    DEFAULT_LATENT_DIM,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_ITEMS,
    DEFAULT_NUM_USERS,
    MatrixFactorization,
)
from fedlccf_prototype.cloud_server.aggregator import (
    FederatedAggregator,
)
from fedlccf_prototype.data.client_data_loader import ClientDataLoader
from fedlccf_prototype.orchestrator.evaluator import Evaluator

logger = logging.getLogger("fedlccf.benchmark")

DEFAULT_ROUNDS = 20
DEFAULT_EPOCHS = 1
DEFAULT_BENCHMARK_GAMMA = 2.0
CSV_HEADER = [
    "scenario",
    "round",
    "global_rmse",
    "global_mae",
    "client_1_rmse",
    "client_1_mae",
    "client_2_rmse",
    "client_2_mae",
    "client_3_rmse",
    "client_3_mae",
    "client_4_rmse",
    "client_4_mae",
    "runtime_seconds",
]


class BenchmarkRunner:
    """
    Coordinates execution of comparative evaluation across Local Only, Vanilla FedAvg, and Fed-LCCF.
    """

    def __init__(
        self,
        data_dir: Optional[Union[str, Path]] = None,
        rounds: int = DEFAULT_ROUNDS,
        epochs_per_round: int = DEFAULT_EPOCHS,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        latent_dim: int = DEFAULT_LATENT_DIM,
        gamma: float = DEFAULT_BENCHMARK_GAMMA,
        seed: int = 42,
    ) -> None:
        self.prototype_dir = _PROTOTYPE_DIR
        self.data_dir = Path(data_dir).resolve() if data_dir else self.prototype_dir / "data"
        self.rounds = int(rounds)
        self.epochs = int(epochs_per_round)
        self.lr = float(learning_rate)
        self.latent_dim = int(latent_dim)
        self.gamma = float(gamma)
        self.seed = int(seed)

        self.evaluator = Evaluator(
            test_db_path=self.data_dir / "test.db",
            data_dir=self.data_dir,
        )

        self.loaders: Dict[int, ClientDataLoader] = {}
        self._cached_samples: Dict[int, Any] = {}
        for cid in range(1, 5):
            db_p = self.data_dir / f"client_{cid}.db"
            if not db_p.exists():
                raise FileNotFoundError(f"Missing client database: {db_p}")
            self.loaders[cid] = ClientDataLoader(db_p)
            self._cached_samples[cid] = self.loaders[cid].get_train_samples()

        self.ablation_telemetry: Dict[str, Any] = {}

    def _create_shared_seed_factors(self) -> np.ndarray:
        """Generate synchronized Round 0 item factor matrix V^(0) shared by federated clients."""
        rng = np.random.RandomState(self.seed)
        return rng.normal(0.0, 0.01, (DEFAULT_NUM_ITEMS, self.latent_dim)).astype(np.float32)

    def _init_client_models(
        self,
        shared_init_factors: Optional[np.ndarray] = None,
        dp_noise_sigma: float = 0.0,
        dp_clip_norm: Optional[float] = None,
    ) -> Dict[int, MatrixFactorization]:
        """Instantiate fresh MatrixFactorization models for Clients 1 to 4."""
        models: Dict[int, MatrixFactorization] = {}
        for cid in range(1, 5):
            models[cid] = MatrixFactorization(
                num_users=DEFAULT_NUM_USERS,
                num_items=DEFAULT_NUM_ITEMS,
                latent_dim=self.latent_dim,
                learning_rate=self.lr,
                client_id=cid,
                dp_clip_norm=dp_clip_norm,
                dp_noise_sigma=dp_noise_sigma,
                random_state=self.seed + cid,
            )
            if shared_init_factors is not None:
                models[cid].set_item_factors(shared_init_factors)
            counts = self.loaders[cid].get_interaction_counts(DEFAULT_NUM_ITEMS)
            models[cid].set_interaction_counts(counts)
            models[cid].initialize_unobserved_items_mean()
        return models

    def run_scenario_local_only(self) -> List[Dict[str, Any]]:
        """Execute Scenario 1: Local Only (no communication)."""
        logger.info("Executing Scenario 1: Local Only (%d rounds, %d epochs/round)...", self.rounds, self.epochs)
        models = self._init_client_models(shared_init_factors=None)
        records: List[Dict[str, Any]] = []

        for r in range(1, self.rounds + 1):
            t_start = time.time()

            for cid in range(1, 5):
                u, i, ratings = self._cached_samples[cid]
                models[cid].fit(u, i, ratings, epochs=self.epochs, shuffle=True)

            t_round = time.time() - t_start
            metrics = self.evaluator.evaluate_models(models, global_item_factors=None, is_local_only=True)

            row = {
                "scenario": "Local Only",
                "round": r,
                "global_rmse": metrics["global_rmse"],
                "global_mae": metrics["global_mae"],
                "client_1_rmse": metrics["client_1_rmse"],
                "client_1_mae": metrics["client_1_mae"],
                "client_2_rmse": metrics["client_2_rmse"],
                "client_2_mae": metrics["client_2_mae"],
                "client_3_rmse": metrics["client_3_rmse"],
                "client_3_mae": metrics["client_3_mae"],
                "client_4_rmse": metrics["client_4_rmse"],
                "client_4_mae": metrics["client_4_mae"],
                "cold_item_rmse": metrics.get("cold_item_rmse", 0.0),
                "rare_item_rmse": metrics.get("rare_item_rmse", 0.0),
                "runtime_seconds": t_round,
            }
            records.append(row)
            logger.info(
                "Local Only [Round %02d/%02d] Global RMSE: %.4f | Client 4 RMSE: %.4f | Time: %.2fs",
                r, self.rounds, metrics["global_rmse"], metrics["client_4_rmse"], t_round
            )

        return records

    def run_scenario_vanilla_fedavg(self) -> List[Dict[str, Any]]:
        """Execute Scenario 2: Vanilla FedAvg (count-weighted FedAvg, gamma=0.0, no Leiden)."""
        logger.info("Executing Scenario 2: Vanilla FedAvg (%d rounds, %d epochs/round)...", self.rounds, self.epochs)
        shared_v0 = self._create_shared_seed_factors()
        models = self._init_client_models(shared_init_factors=shared_v0)
        aggregator = FederatedAggregator(
            num_items=DEFAULT_NUM_ITEMS,
            latent_dim=self.latent_dim,
            gamma=0.0,
            random_state=self.seed,
            init_scale=0.01,
        )
        records: List[Dict[str, Any]] = []
        global_factors = shared_v0.copy()

        for r in range(1, self.rounds + 1):
            t_start = time.time()

            uploads: Dict[int, Dict[str, Any]] = {}
            for cid in range(1, 5):
                u, i, ratings = self._cached_samples[cid]
                models[cid].fit(u, i, ratings, epochs=self.epochs, shuffle=True)
                uploads[cid] = models[cid].get_upload_payload_dict(round_num=r, client_id=cid, sparse=False)

            # Pure Vanilla FedAvg (count-weighted empirical mean across all rounds)
            factors_list = [np.asarray(uploads[cid]["item_factors"], dtype=np.float32) for cid in sorted(uploads.keys())]
            counts_list = [np.asarray(uploads[cid]["item_counts"], dtype=np.float32) for cid in sorted(uploads.keys())]
            all_factors = np.stack(factors_list, axis=0)
            all_counts = np.stack(counts_list, axis=0)
            total_counts = np.sum(all_counts, axis=0)
            observed_mask = total_counts > 0.0
            weighted_sum = np.sum(all_counts[:, :, None] * all_factors, axis=0)

            new_global_factors = global_factors.copy()
            new_global_factors[observed_mask] = weighted_sum[observed_mask] / total_counts[observed_mask, None]
            global_factors = new_global_factors.astype(np.float32)

            for cid in range(1, 5):
                models[cid].set_item_factors(global_factors)

            t_round = time.time() - t_start
            metrics = self.evaluator.evaluate_models(models, global_item_factors=global_factors, is_local_only=False)

            row = {
                "scenario": "Vanilla FedAvg",
                "round": r,
                "global_rmse": metrics["global_rmse"],
                "global_mae": metrics["global_mae"],
                "client_1_rmse": metrics["client_1_rmse"],
                "client_1_mae": metrics["client_1_mae"],
                "client_2_rmse": metrics["client_2_rmse"],
                "client_2_mae": metrics["client_2_mae"],
                "client_3_rmse": metrics["client_3_rmse"],
                "client_3_mae": metrics["client_3_mae"],
                "client_4_rmse": metrics["client_4_rmse"],
                "client_4_mae": metrics["client_4_mae"],
                "cold_item_rmse": metrics.get("cold_item_rmse", 0.0),
                "rare_item_rmse": metrics.get("rare_item_rmse", 0.0),
                "runtime_seconds": t_round,
            }
            records.append(row)
            logger.info(
                "Vanilla FedAvg [Round %02d/%02d] Global RMSE: %.4f | Client 4 RMSE: %.4f | Time: %.2fs",
                r, self.rounds, metrics["global_rmse"], metrics["client_4_rmse"], t_round
            )

        return records

    def run_scenario_fed_lccf(
        self,
        dp_noise_sigma: float = 0.0,
        dp_clip_norm: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Execute Scenario 3: Fed-LCCF (3-Phase Warmup + Leiden + Non-Compounding Shrinkage
        + Private User-Community Personalization + Sparse Upload).
        """
        logger.info(
            "Executing Scenario 3: Fed-LCCF (%d rounds, %d epochs/round, gamma=%.2f, dp_sigma=%.4f)...",
            self.rounds, self.epochs, self.gamma, dp_noise_sigma,
        )
        shared_v0 = self._create_shared_seed_factors()
        models = self._init_client_models(
            shared_init_factors=shared_v0,
            dp_noise_sigma=dp_noise_sigma,
            dp_clip_norm=dp_clip_norm,
        )
        aggregator = FederatedAggregator(
            num_items=DEFAULT_NUM_ITEMS,
            latent_dim=self.latent_dim,
            gamma=self.gamma,
            gamma_decay=0.88,
            random_state=self.seed,
            init_scale=0.01,
        )
        records: List[Dict[str, Any]] = []

        # Measure Client 4 payload sizes on Round 1 for bandwidth telemetry
        legacy_bytes = len(json.dumps(models[4].get_upload_payload_dict(1, 4, sparse=False, include_legacy_aliases=True)).encode("utf-8"))
        dedup_bytes = len(json.dumps(models[4].get_upload_payload_dict(1, 4, sparse=False, include_legacy_aliases=False)).encode("utf-8"))
        sparse_payload = models[4].get_upload_payload_dict(1, 4, sparse=True)
        sparse_bytes = len(json.dumps(sparse_payload).encode("utf-8"))
        sparse_gzip_bytes = len(gzip.compress(json.dumps(sparse_payload).encode("utf-8")))

        for r in range(1, self.rounds + 1):
            t_start = time.time()

            if r >= 6 and aggregator.community_map is not None and aggregator.centroids is not None:
                for cid in range(1, 5):
                    models[cid].set_community_info(
                        community_map=aggregator.community_map,
                        centroids=aggregator.centroids,
                        activate_anchoring=True,
                    )

            uploads: Dict[int, Dict[str, Any]] = {}
            for cid in range(1, 5):
                u, i, ratings = self._cached_samples[cid]
                models[cid].fit(u, i, ratings, epochs=self.epochs, shuffle=True)
                uploads[cid] = models[cid].get_upload_payload_dict(round_num=r, client_id=cid, sparse=True)

            global_factors = aggregator.aggregate_round(r, uploads)
            training_factors = aggregator.get_training_factors(r)

            for cid in range(1, 5):
                models[cid].set_item_factors(training_factors if training_factors is not None else global_factors)

            t_round = time.time() - t_start
            metrics = self.evaluator.evaluate_models(models, global_item_factors=global_factors, is_local_only=False)

            row = {
                "scenario": "Fed-LCCF",
                "round": r,
                "global_rmse": metrics["global_rmse"],
                "global_mae": metrics["global_mae"],
                "client_1_rmse": metrics["client_1_rmse"],
                "client_1_mae": metrics["client_1_mae"],
                "client_2_rmse": metrics["client_2_rmse"],
                "client_2_mae": metrics["client_2_mae"],
                "client_3_rmse": metrics["client_3_rmse"],
                "client_3_mae": metrics["client_3_mae"],
                "client_4_rmse": metrics["client_4_rmse"],
                "client_4_mae": metrics["client_4_mae"],
                "cold_item_rmse": metrics.get("cold_item_rmse", 0.0),
                "rare_item_rmse": metrics.get("rare_item_rmse", 0.0),
                "runtime_seconds": t_round,
            }
            records.append(row)
            phase_tag = f"Phase {aggregator.current_phase}"
            logger.info(
                "Fed-LCCF [%s Round %02d/%02d] Global RMSE: %.4f | Client 4 RMSE: %.4f | Time: %.2fs",
                phase_tag, r, self.rounds, metrics["global_rmse"], metrics["client_4_rmse"], t_round
            )

        if dp_noise_sigma == 0.0:
            meta = aggregator.clustering_metadata or {}
            self.ablation_telemetry["leiden_clustering"] = {
                "num_communities": aggregator.num_communities,
                "modularity": round(float(meta.get("modularity", 0.0)), 4),
                "community_sizes": {str(k): int(v) for k, v in (meta.get("community_sizes") or {}).items()},
            }
            self.ablation_telemetry["client_4_upload_bandwidth_bytes"] = {
                "legacy_duplicate_dense_json": legacy_bytes,
                "deduplicated_dense_json": dedup_bytes,
                "sparse_observed_only_json": sparse_bytes,
                "sparse_gzip_compressed": sparse_gzip_bytes,
                "reduction_sparse_vs_legacy_pct": round((1.0 - sparse_bytes / max(legacy_bytes, 1)) * 100.0, 2),
                "reduction_sparse_gzip_vs_legacy_pct": round((1.0 - sparse_gzip_bytes / max(legacy_bytes, 1)) * 100.0, 2),
            }

        return records

    def run_all(self) -> List[Dict[str, Any]]:
        """Execute all 3 benchmark scenarios sequentially and return 60 rows."""
        all_records: List[Dict[str, Any]] = []

        t_total_start = time.time()
        print("=" * 80)
        print("Fed-LCCF Comparative Benchmark: Running 3 Scenarios x 20 Rounds")
        print("=" * 80)

        print("\n[*] Starting Scenario 1/3: Local Only ...")
        rec_local = self.run_scenario_local_only()
        all_records.extend(rec_local)

        print("\n[*] Starting Scenario 2/3: Vanilla FedAvg ...")
        rec_fedavg = self.run_scenario_vanilla_fedavg()
        all_records.extend(rec_fedavg)

        print("\n[*] Starting Scenario 3/3: Fed-LCCF ...")
        rec_fedlccf = self.run_scenario_fed_lccf()
        all_records.extend(rec_fedlccf)

        total_time = time.time() - t_total_start
        self.ablation_telemetry["total_benchmark_runtime_seconds"] = round(total_time, 3)
        self.ablation_telemetry["round_20_summary"] = {
            r["scenario"]: {
                "global_rmse": round(r["global_rmse"], 4),
                "global_mae": round(r["global_mae"], 4),
                "client_4_rmse": round(r["client_4_rmse"], 4),
                "client_4_mae": round(r["client_4_mae"], 4),
                "cold_item_rmse": round(r.get("cold_item_rmse", 0.0), 4),
                "rare_item_rmse": round(r.get("rare_item_rmse", 0.0), 4),
            }
            for r in (rec_local[-1], rec_fedavg[-1], rec_fedlccf[-1])
        }

        print("\n" + "=" * 80)
        print(f"[PASS] All 3 Scenarios (60 rounds) completed in {total_time:.2f} seconds!")
        print("=" * 80)

        return all_records

    def save_csv(self, records: List[Dict[str, Any]], output_path: Union[str, Path]) -> Path:
        """Export benchmark records to CSV strictly matching CSV_HEADER."""
        out_p = Path(output_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

        with open(out_p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_HEADER, extrasaction="ignore")
            writer.writeheader()
            for r in records:
                writer.writerow(r)

        logger.info("Exported %d benchmark rows to %s", len(records), out_p)
        return out_p

    def save_ablation_summary(self, output_path: Union[str, Path]) -> Path:
        """Export detailed optimization & ablation telemetry JSON."""
        out_p = Path(output_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(self.ablation_telemetry, f, indent=2, ensure_ascii=False)
        return out_p

    def plot_convergence(
        self,
        records: List[Dict[str, Any]],
        output_plot_path: Union[str, Path],
    ) -> Path:
        """Generate high-resolution 300 DPI convergence plot."""
        out_p = Path(output_plot_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)

        data: Dict[str, Dict[str, List[float]]] = {
            "Local Only": {"rounds": [], "global_rmse": [], "client_4_rmse": []},
            "Vanilla FedAvg": {"rounds": [], "global_rmse": [], "client_4_rmse": []},
            "Fed-LCCF": {"rounds": [], "global_rmse": [], "client_4_rmse": []},
        }

        for row in records:
            scen = row["scenario"]
            if scen in data:
                data[scen]["rounds"].append(row["round"])
                data[scen]["global_rmse"].append(row["global_rmse"])
                data[scen]["client_4_rmse"].append(row["client_4_rmse"])

        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.titlesize": 15,
        })

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

        styles = {
            "Local Only": {"color": "#6c757d", "linestyle": "--", "marker": "o", "label": "Local Only (No FL)"},
            "Vanilla FedAvg": {"color": "#1f77b4", "linestyle": "-", "marker": "s", "label": "Vanilla FedAvg (Standard FL)"},
            "Fed-LCCF": {"color": "#d62728", "linestyle": "-", "marker": "^", "label": f"Fed-LCCF (Leiden + Shrinkage gamma={self.gamma if hasattr(self, 'gamma') else DEFAULT_BENCHMARK_GAMMA})"},
        }

        # Subplot 1: Global Test RMSE
        for scen, style in styles.items():
            if scen in data and len(data[scen]["rounds"]) > 0:
                ax1.plot(
                    data[scen]["rounds"],
                    data[scen]["global_rmse"],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    markersize=5,
                    linewidth=2.0,
                    label=style["label"],
                    alpha=0.9,
                )

        ax1.axvline(x=5, color="#d62728", linestyle="--", linewidth=2.0, alpha=0.85, label="Leiden Community Activation (Round 5 -> 6)")
        ax1.text(5.25, 1.90, "Leiden\nActivation\n(R5 -> R6)", color="#d62728", fontsize=8.5, fontweight="bold", va="center")
        ax1.set_title("Global Test RMSE Convergence (All 943 Users)", fontweight="bold", pad=12)
        ax1.set_xlabel("Communication Round", fontweight="bold")
        ax1.set_ylabel("Test Set RMSE", fontweight="bold")
        ax1.set_xticks(range(1, 21, 2))
        ax1.set_xlim(0.5, 24.0)
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(loc="upper right", framealpha=0.95, edgecolor="#cccccc")

        # Zoomed inset on Rounds 5..20 to highlight post-Leiden separation clearly
        if len(data["Fed-LCCF"]["rounds"]) >= 20:
            ins1 = ax1.inset_axes([0.46, 0.30, 0.50, 0.35])
            for scen in ("Vanilla FedAvg", "Fed-LCCF"):
                st = styles[scen]
                ins1.plot(
                    data[scen]["rounds"][4:],
                    data[scen]["global_rmse"][4:],
                    color=st["color"],
                    linestyle=st["linestyle"],
                    marker=st["marker"],
                    markersize=3.5,
                    linewidth=1.6,
                )
            ins1.set_title("Zoom: Rounds 5–20 (Phase 3)", fontsize=8.5, fontweight="bold")
            ins1.set_xlim(4.8, 20.3)
            ins1.grid(True, linestyle=":", alpha=0.5)
            ins1.tick_params(labelsize=8)

        offsets = {"Local Only": 0.035, "Vanilla FedAvg": 0.005, "Fed-LCCF": -0.045}
        for scen, style in styles.items():
            if scen in data and len(data[scen]["global_rmse"]) >= 20:
                val = data[scen]["global_rmse"][-1]
                y_pos = val + offsets.get(scen, 0.0)
                ax1.annotate(
                    f"{scen}: {val:.4f}",
                    xy=(20, val),
                    xytext=(20.5, y_pos),
                    arrowprops=dict(arrowstyle="->", color=style["color"], lw=0.8),
                    fontweight="bold",
                    color=style["color"],
                    fontsize=8.5,
                    verticalalignment="center",
                )

        # Subplot 2: Client 4 Test RMSE
        for scen, style in styles.items():
            if scen in data and len(data[scen]["rounds"]) > 0:
                ax2.plot(
                    data[scen]["rounds"],
                    data[scen]["client_4_rmse"],
                    color=style["color"],
                    linestyle=style["linestyle"],
                    marker=style["marker"],
                    markersize=5,
                    linewidth=2.0,
                    label=style["label"],
                    alpha=0.9,
                )

        ax2.axvline(x=5, color="#d62728", linestyle="--", linewidth=2.0, alpha=0.85, label="Leiden Community Activation (Round 5 -> 6)")
        ax2.text(5.25, 2.00, "Leiden\nActivation\n(R5 -> R6)", color="#d62728", fontsize=8.5, fontweight="bold", va="center")
        ax2.set_title("Client 4 Test RMSE (Cold-Start Partition, 51.8% Missing Items)", fontweight="bold", pad=12)
        ax2.set_xlabel("Communication Round", fontweight="bold")
        ax2.set_ylabel("Client 4 Test Set RMSE", fontweight="bold")
        ax2.set_xticks(range(1, 21, 2))
        ax2.set_xlim(0.5, 24.0)
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(loc="upper right", framealpha=0.95, edgecolor="#cccccc")

        # Zoomed inset on Rounds 5..20 for Client 4 Cold-Start partition
        if len(data["Fed-LCCF"]["rounds"]) >= 20:
            ins2 = ax2.inset_axes([0.46, 0.30, 0.50, 0.35])
            for scen in ("Vanilla FedAvg", "Fed-LCCF"):
                st = styles[scen]
                ins2.plot(
                    data[scen]["rounds"][4:],
                    data[scen]["client_4_rmse"][4:],
                    color=st["color"],
                    linestyle=st["linestyle"],
                    marker=st["marker"],
                    markersize=3.5,
                    linewidth=1.6,
                )
            ins2.set_title("Zoom: Client 4 Rounds 5–20", fontsize=8.5, fontweight="bold")
            ins2.set_xlim(4.8, 20.3)
            ins2.grid(True, linestyle=":", alpha=0.5)
            ins2.tick_params(labelsize=8)

        for scen, style in styles.items():
            if scen in data and len(data[scen]["client_4_rmse"]) >= 20:
                val = data[scen]["client_4_rmse"][-1]
                y_pos = val + offsets.get(scen, 0.0)
                ax2.annotate(
                    f"{scen}: {val:.4f}",
                    xy=(20, val),
                    xytext=(20.5, y_pos),
                    arrowprops=dict(arrowstyle="->", color=style["color"], lw=0.8),
                    fontweight="bold",
                    color=style["color"],
                    fontsize=8.5,
                    verticalalignment="center",
                )

        fig.suptitle(
            "Fed-LCCF Comparative Evaluation: Convergence Across 20 Rounds (MovieLens 100K)",
            fontsize=15,
            fontweight="bold",
            y=0.98,
        )

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(out_p, dpi=300, bbox_inches="tight")
        plt.close(fig)

        logger.info("Generated 300 DPI convergence plot: %s", out_p)
        return out_p

    @classmethod
    def plot_from_csv(cls, csv_path: Union[str, Path], output_plot_path: Union[str, Path]) -> Path:
        """Render convergence plot directly from existing CSV records."""
        records: List[Dict[str, Any]] = []
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                records.append({
                    "scenario": r["scenario"],
                    "round": int(r["round"]),
                    "global_rmse": float(r["global_rmse"]),
                    "global_mae": float(r["global_mae"]),
                    "client_1_rmse": float(r["client_1_rmse"]),
                    "client_1_mae": float(r["client_1_mae"]),
                    "client_2_rmse": float(r["client_2_rmse"]),
                    "client_2_mae": float(r["client_2_mae"]),
                    "client_3_rmse": float(r["client_3_rmse"]),
                    "client_3_mae": float(r["client_3_mae"]),
                    "client_4_rmse": float(r["client_4_rmse"]),
                    "client_4_mae": float(r["client_4_mae"]),
                    "runtime_seconds": float(r["runtime_seconds"]),
                })
        dummy = cls.__new__(cls)
        dummy.gamma = DEFAULT_BENCHMARK_GAMMA
        return dummy.plot_convergence(records, output_plot_path)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for benchmark."""
    parser = argparse.ArgumentParser(
        prog="python -m fedlccf_prototype.orchestrator.benchmark",
        description="Fed-LCCF Comparative Benchmark & Convergence Plotter",
    )
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="Number of rounds (default: 20)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Local epochs per round (default: 1)")
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE, help="Learning rate (default: 0.01)")
    parser.add_argument("--latent-dim", type=int, default=DEFAULT_LATENT_DIM, help="Latent dim d (default: 32)")
    parser.add_argument("--gamma", type=float, default=DEFAULT_BENCHMARK_GAMMA, help="Phase 3 shrinkage gamma (default: 2.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing client SQLite databases")
    parser.add_argument("--output-csv", type=str, default=None, help="Output CSV path (default: fedlccf_prototype/benchmark_results.csv)")
    parser.add_argument("--output-plot", type=str, default=None, help="Output PNG plot path (default: fedlccf_prototype/convergence_plot.png)")
    parser.add_argument("--skip-plot", action="store_true", help="Skip generating the PNG plot")
    parser.add_argument("--plot-only", action="store_true", help="Re-generate plot from existing CSV without re-running training")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)

    prototype_dir = _PROTOTYPE_DIR
    csv_path = Path(args.output_csv).resolve() if args.output_csv else prototype_dir / "benchmark_results.csv"
    plot_path = Path(args.output_plot).resolve() if args.output_plot else prototype_dir / "convergence_plot.png"
    ablation_path = csv_path.parent / "ablation_summary.json"

    if args.plot_only:
        if not csv_path.exists():
            raise FileNotFoundError(f"Cannot generate plot, CSV missing at: {csv_path}")
        BenchmarkRunner.plot_from_csv(csv_path, plot_path)
        print(f"[+] Re-generated 300 DPI convergence plot from {csv_path}: {plot_path}")
        return 0

    runner = BenchmarkRunner(
        data_dir=args.data_dir,
        rounds=args.rounds,
        epochs_per_round=args.epochs,
        learning_rate=args.lr,
        latent_dim=args.latent_dim,
        gamma=args.gamma,
        seed=args.seed,
    )

    records = runner.run_all()
    runner.save_csv(records, csv_path)
    runner.save_ablation_summary(ablation_path)
    print(f"[+] Saved benchmark CSV: {csv_path} ({len(records)} rows)")
    print(f"[+] Saved ablation telemetry JSON: {ablation_path}")

    if not args.skip_plot:
        runner.plot_convergence(records, plot_path)
        print(f"[+] Saved 300 DPI convergence plot: {plot_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
