"""
Fed-LCCF Comparative Benchmark, Ablation & Differential Privacy Evaluation Engine.

Executes and evaluates the unified 80k/20k MovieLens 100K benchmark across all 7 models:
1. Centralized LCCF (Base Paper: Tokala et al., Scientific Reports 2026)
2. Centralized Biased MF (Single-machine Biased MF)
3. Local Only (4 isolated clients training Pure MF)
4. Vanilla FedAvg (Pure MF, count-weighted FedAvg, no Leiden)
5. Biased FedAvg (Biased MF with local mu_k, b_u, u_u; synchronized b_i, v_i; no Leiden)
6. Fed-LCCF (old) (Historical Pure MF + Round-5 Modularity Leiden + gamma=2.0, epochs=1)
7. Fed-LCCF (optimized) (Biased MF + Leiden RBConfiguration + Dynamic Re-clustering
   + Dual Shrinkage on v_i & b_i + FedProx + Server FedAvgM + LR decay + B_{u,c} + Sparse Upload)

Also executes:
- 4-variant Ablation Study isolating Leiden Shrinkage vs. private user-community bias B_{u,c}.
- Differential Privacy (DP) sweep across dp_sigma = 0.0 and multiple dp_sigma > 0 levels.

Outputs:
- benchmark_results.csv: Backward-compatible 60 rows (Local Only, Vanilla FedAvg, Fed-LCCF x 20 rounds).
- benchmark_full_results.csv: Full 7-model comparison CSV with Cold/Rare RMSE.
- ablation_summary.json: Structured JSON with 7-model comparison, 4-variant ablation,
  DP sweep, Leiden clustering metadata, and Client 4 bandwidth telemetry.
- convergence_plot.png: 300 DPI publication-grade convergence figure.
"""

import argparse
import csv
import gzip
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

# Set headless matplotlib backend before importing pyplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure repo root is in sys.path
_CURRENT_DIR = Path(__file__).resolve().parent
_PROTOTYPE_DIR = _CURRENT_DIR.parent
_WORKSPACE_ROOT = _PROTOTYPE_DIR
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from client_ml.local_mf import (
    DEFAULT_EPOCHS_PER_ROUND,
    DEFAULT_INIT_SCALE,
    DEFAULT_LAMBDA_ANCHOR,
    DEFAULT_LATENT_DIM,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_ITEMS,
    DEFAULT_NUM_USERS,
    MatrixFactorization,
)
from cloud_server.aggregator import (
    DEFAULT_GAMMA,
    DEFAULT_GAMMA_DECAY,
    FederatedAggregator,
)
from data.client_data_loader import ClientDataLoader
from orchestrator.baselines import (
    CentralizedBiasedMFBaseline,
    CentralizedLCCFBaseline,
)
from orchestrator.evaluator import Evaluator

logger = logging.getLogger("fedlccf.benchmark")

DEFAULT_ROUNDS = 20
DEFAULT_EPOCHS = DEFAULT_EPOCHS_PER_ROUND  # 5
DEFAULT_BENCHMARK_GAMMA = DEFAULT_GAMMA     # 10.0

# Optimized Fed-LCCF canonical hyperparameters (aligned with run_simulation.py)
DEFAULT_OPT_BIAS_GAMMA = 4.0
DEFAULT_OPT_GAMMA_DECAY = DEFAULT_GAMMA_DECAY  # 0.88
DEFAULT_OPT_LAMBDA_ANCHOR = DEFAULT_LAMBDA_ANCHOR  # 0.02
DEFAULT_OPT_FEDPROX_MU = 0.02
DEFAULT_OPT_LR_DECAY = 0.89
DEFAULT_OPT_LEIDEN_OBJECTIVE = "rb"
DEFAULT_OPT_LEIDEN_RESOLUTION = 1.5
DEFAULT_OPT_LEIDEN_ITERATIONS = 5
DEFAULT_OPT_RECLUSTER_INTERVAL = 5
DEFAULT_OPT_SERVER_OPTIMIZER = "fedavgm"
DEFAULT_OPT_SERVER_LR = 1.0
DEFAULT_OPT_SERVER_MOMENTUM = 0.25
DEFAULT_DP_CLIP_NORM = 1.0
DEFAULT_DP_SIGMA_SWEEP = [0.0, 0.01, 0.02, 0.05, 0.10]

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

FULL_CSV_HEADER = CSV_HEADER + ["cold_item_rmse", "rare_item_rmse"]


class BenchmarkRunner:
    """
    Coordinates execution of comparative evaluation across all baselines,
    Fed-LCCF (old), Fed-LCCF (optimized), ablation variants, and DP sweep.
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
        init_scale: float = DEFAULT_INIT_SCALE,
        bias_gamma: Optional[float] = DEFAULT_OPT_BIAS_GAMMA,
        gamma_decay: float = DEFAULT_OPT_GAMMA_DECAY,
        lambda_anchor: float = DEFAULT_OPT_LAMBDA_ANCHOR,
        fedprox_mu: float = DEFAULT_OPT_FEDPROX_MU,
        lr_decay: float = DEFAULT_OPT_LR_DECAY,
        leiden_objective: str = DEFAULT_OPT_LEIDEN_OBJECTIVE,
        leiden_resolution: Optional[float] = DEFAULT_OPT_LEIDEN_RESOLUTION,
        leiden_iterations: int = DEFAULT_OPT_LEIDEN_ITERATIONS,
        recluster_interval: Optional[int] = DEFAULT_OPT_RECLUSTER_INTERVAL,
        recluster_rounds: Optional[List[int]] = None,
        server_optimizer: str = DEFAULT_OPT_SERVER_OPTIMIZER,
        server_lr: Optional[float] = DEFAULT_OPT_SERVER_LR,
        server_momentum: float = DEFAULT_OPT_SERVER_MOMENTUM,
        use_biases: bool = True,
        enable_user_community_bias: bool = True,
        reg_bu: Optional[float] = None,
        reg_bi: Optional[float] = None,
        dp_clip_norm: Optional[float] = DEFAULT_DP_CLIP_NORM,
    ) -> None:
        self.prototype_dir = _PROTOTYPE_DIR
        self.data_dir = Path(data_dir).resolve() if data_dir else self.prototype_dir / "data"
        self.rounds = int(rounds)
        self.epochs = int(epochs_per_round)
        self.lr = float(learning_rate)
        self.latent_dim = int(latent_dim)
        self.gamma = float(gamma)
        self.seed = int(seed)
        self.init_scale = float(init_scale)
        self.bias_gamma = float(bias_gamma) if bias_gamma is not None else self.gamma
        self.gamma_decay = float(gamma_decay)
        self.lambda_anchor = float(lambda_anchor)
        self.fedprox_mu = float(fedprox_mu)
        self.lr_decay = float(lr_decay)
        self.leiden_objective = str(leiden_objective)
        self.leiden_resolution = leiden_resolution
        self.leiden_iterations = int(leiden_iterations)
        self.recluster_interval = recluster_interval
        self.recluster_rounds = list(recluster_rounds) if recluster_rounds is not None else None
        self.server_optimizer = str(server_optimizer)
        self.server_lr = server_lr
        self.server_momentum = float(server_momentum)
        self.use_biases = bool(use_biases)
        self.enable_user_community_bias = bool(enable_user_community_bias)
        self.reg_bu = reg_bu
        self.reg_bi = reg_bi
        self.dp_clip_norm = dp_clip_norm

        self.evaluator = Evaluator(
            test_db_path=self.data_dir / "test.db",
            data_dir=self.data_dir,
        )

        self.loaders: Dict[int, ClientDataLoader] = {}
        self._cached_samples: Dict[int, Any] = {}
        self._cached_counts: Dict[int, np.ndarray] = {}
        for cid in range(1, 5):
            db_p = self.data_dir / f"client_{cid}.db"
            if not db_p.exists():
                raise FileNotFoundError(f"Missing client database: {db_p}")
            self.loaders[cid] = ClientDataLoader(db_p)
            self._cached_samples[cid] = self.loaders[cid].get_train_samples()
            self._cached_counts[cid] = self.loaders[cid].get_interaction_counts(DEFAULT_NUM_ITEMS)

        self.ablation_telemetry: Dict[str, Any] = {}

    def _create_shared_seed_factors(self) -> np.ndarray:
        """Generate synchronized Round 0 item factor matrix V^(0) shared by federated clients."""
        rng = np.random.RandomState(self.seed)
        return rng.normal(0.0, self.init_scale, (DEFAULT_NUM_ITEMS, self.latent_dim)).astype(np.float32)

    def _init_client_models(
        self,
        shared_init_factors: Optional[np.ndarray] = None,
        dp_noise_sigma: float = 0.0,
        dp_clip_norm: Optional[float] = None,
        dp_count_sigma: float = 0.0,
        use_biases: bool = False,
        lambda_anchor: float = DEFAULT_LAMBDA_ANCHOR,
        enable_user_community_bias: bool = True,
        fedprox_mu: float = 0.0,
        lr_decay: float = 1.0,
        reg_bu: Optional[float] = None,
        reg_bi: Optional[float] = None,
        learning_rate: Optional[float] = None,
    ) -> Dict[int, MatrixFactorization]:
        """Instantiate fresh MatrixFactorization models for Clients 1 to 4."""
        models: Dict[int, MatrixFactorization] = {}
        eff_lr = self.lr if learning_rate is None else float(learning_rate)
        zero_biases = np.zeros(DEFAULT_NUM_ITEMS, dtype=np.float32)

        for cid in range(1, 5):
            models[cid] = MatrixFactorization(
                num_users=DEFAULT_NUM_USERS,
                num_items=DEFAULT_NUM_ITEMS,
                latent_dim=self.latent_dim,
                learning_rate=eff_lr,
                client_id=cid,
                lambda_anchor=lambda_anchor,
                enable_user_community_bias=enable_user_community_bias,
                dp_clip_norm=dp_clip_norm,
                dp_noise_sigma=dp_noise_sigma,
                dp_count_sigma=dp_count_sigma,
                random_state=self.seed + cid,
                init_scale=self.init_scale,
                use_biases=use_biases,
                reg_bu=reg_bu,
                reg_bi=reg_bi,
                fedprox_mu=fedprox_mu,
                lr_decay=lr_decay,
            )
            if shared_init_factors is not None:
                models[cid].set_global_factors(
                    shared_init_factors,
                    item_biases=zero_biases if use_biases else None,
                )
                models[cid].set_item_factors(shared_init_factors)
                if use_biases:
                    models[cid].set_item_biases(zero_biases)
                models[cid].set_proximal_reference(
                    shared_init_factors,
                    zero_biases if use_biases else None,
                )
            models[cid].set_interaction_counts(self._cached_counts[cid])
            models[cid].initialize_unobserved_items_mean()
        return models

    @staticmethod
    def _format_round_row(
        scenario: str,
        round_num: int,
        metrics: Dict[str, float],
        runtime_seconds: float,
    ) -> Dict[str, Any]:
        return {
            "scenario": scenario,
            "round": int(round_num),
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
            "runtime_seconds": float(runtime_seconds),
        }

    @staticmethod
    def _summarize_final_metrics(row: Dict[str, Any], total_runtime: float) -> Dict[str, Any]:
        return {
            "global_rmse": round(float(row["global_rmse"]), 4),
            "global_mae": round(float(row["global_mae"]), 4),
            "client_1_rmse": round(float(row["client_1_rmse"]), 4),
            "client_1_mae": round(float(row["client_1_mae"]), 4),
            "client_2_rmse": round(float(row["client_2_rmse"]), 4),
            "client_2_mae": round(float(row["client_2_mae"]), 4),
            "client_3_rmse": round(float(row["client_3_rmse"]), 4),
            "client_3_mae": round(float(row["client_3_mae"]), 4),
            "client_4_rmse": round(float(row["client_4_rmse"]), 4),
            "client_4_mae": round(float(row["client_4_mae"]), 4),
            "cold_item_rmse": round(float(row.get("cold_item_rmse", 0.0)), 4),
            "rare_item_rmse": round(float(row.get("rare_item_rmse", 0.0)), 4),
            "runtime_seconds": round(float(total_runtime), 3),
        }

    # --------------------------------------------------------------------------
    # Scenario Runners
    # --------------------------------------------------------------------------

    def run_scenario_local_only(self) -> List[Dict[str, Any]]:
        """Execute Local Only (4 isolated clients training Pure MF, no communication)."""
        logger.info("Executing Scenario: Local Only (%d rounds, %d epochs/round)...", self.rounds, self.epochs)
        models = self._init_client_models(shared_init_factors=None, use_biases=False)
        records: List[Dict[str, Any]] = []

        for r in range(1, self.rounds + 1):
            t_start = time.time()
            for cid in range(1, 5):
                u, i, ratings = self._cached_samples[cid]
                models[cid].fit(u, i, ratings, epochs=self.epochs, shuffle=True, round_num=r)

            t_round = time.time() - t_start
            metrics = self.evaluator.evaluate_models(models, global_item_factors=None, is_local_only=True)
            row = self._format_round_row("Local Only", r, metrics, t_round)
            records.append(row)
            logger.info(
                "Local Only [Round %02d/%02d] Global RMSE: %.4f | Client 4 RMSE: %.4f | Time: %.2fs",
                r, self.rounds, metrics["global_rmse"], metrics["client_4_rmse"], t_round,
            )

        return records

    def _run_fedavg_variant(
        self,
        scenario_name: str,
        use_biases: bool,
    ) -> List[Dict[str, Any]]:
        """Execute count-weighted FedAvg (Pure MF or Biased MF) without Leiden."""
        logger.info(
            "Executing Scenario: %s (%d rounds, %d epochs/round, use_biases=%s)...",
            scenario_name, self.rounds, self.epochs, use_biases,
        )
        shared_v0 = self._create_shared_seed_factors()
        models = self._init_client_models(shared_init_factors=shared_v0, use_biases=use_biases)
        records: List[Dict[str, Any]] = []
        global_factors = shared_v0.copy()
        global_biases: Optional[np.ndarray] = np.zeros(DEFAULT_NUM_ITEMS, dtype=np.float32) if use_biases else None

        for r in range(1, self.rounds + 1):
            t_start = time.time()

            uploads: Dict[int, Dict[str, Any]] = {}
            for cid in range(1, 5):
                u, i, ratings = self._cached_samples[cid]
                models[cid].fit(u, i, ratings, epochs=self.epochs, shuffle=True, round_num=r)
                uploads[cid] = models[cid].get_upload_payload_dict(round_num=r, client_id=cid, sparse=False)

            factors_list = [np.asarray(uploads[cid]["item_factors"], dtype=np.float32) for cid in range(1, 5)]
            counts_list = [np.asarray(uploads[cid]["item_counts"], dtype=np.float32) for cid in range(1, 5)]
            all_factors = np.stack(factors_list, axis=0)
            all_counts = np.stack(counts_list, axis=0)
            total_counts = np.sum(all_counts, axis=0)
            observed_mask = total_counts > 0.0

            weighted_sum = np.sum(all_counts[:, :, None] * all_factors, axis=0)
            new_global_factors = global_factors.copy()
            new_global_factors[observed_mask] = weighted_sum[observed_mask] / total_counts[observed_mask, None]
            global_factors = new_global_factors.astype(np.float32)

            if use_biases and global_biases is not None:
                bias_list = [np.asarray(uploads[cid]["item_biases"], dtype=np.float32) for cid in range(1, 5)]
                all_biases = np.stack(bias_list, axis=0)
                bias_wsum = np.sum(all_counts * all_biases, axis=0)
                new_global_biases = global_biases.copy()
                new_global_biases[observed_mask] = bias_wsum[observed_mask] / total_counts[observed_mask]
                global_biases = new_global_biases.astype(np.float32)

            for cid in range(1, 5):
                models[cid].set_global_factors(global_factors, item_biases=global_biases)
                models[cid].set_item_factors(global_factors)
                if use_biases and global_biases is not None:
                    models[cid].set_item_biases(global_biases)
                models[cid].set_proximal_reference(global_factors, global_biases)

            t_round = time.time() - t_start
            metrics = self.evaluator.evaluate_models(
                models,
                global_item_factors=global_factors,
                global_item_biases=global_biases,
                is_local_only=False,
            )
            row = self._format_round_row(scenario_name, r, metrics, t_round)
            records.append(row)
            logger.info(
                "%s [Round %02d/%02d] Global RMSE: %.4f | Client 4 RMSE: %.4f | Time: %.2fs",
                scenario_name, r, self.rounds, metrics["global_rmse"], metrics["client_4_rmse"], t_round,
            )

        return records

    def run_scenario_vanilla_fedavg(self) -> List[Dict[str, Any]]:
        """Execute Vanilla FedAvg (Pure MF, count-weighted FedAvg, no Leiden)."""
        return self._run_fedavg_variant("Vanilla FedAvg", use_biases=False)

    def run_scenario_biased_fedavg(self) -> List[Dict[str, Any]]:
        """Execute Biased FedAvg (Biased MF, count-weighted FedAvg, no Leiden/shrinkage/B_uc)."""
        return self._run_fedavg_variant("Biased FedAvg", use_biases=True)

    def _run_fed_lccf_configured(
        self,
        scenario_name: str,
        epochs_per_round: int,
        learning_rate: float,
        gamma: float,
        bias_gamma: Optional[float],
        gamma_decay: float,
        use_biases: bool,
        lambda_anchor: float,
        enable_user_community_bias: bool,
        fedprox_mu: float,
        lr_decay: float,
        leiden_objective: str,
        leiden_resolution: Optional[float],
        leiden_iterations: int,
        recluster_interval: Optional[int],
        recluster_rounds: Optional[List[int]],
        server_optimizer: str,
        server_lr: Optional[float],
        server_momentum: float,
        dp_noise_sigma: float = 0.0,
        dp_clip_norm: Optional[float] = None,
        dp_count_sigma: float = 0.0,
        sparse_upload: bool = True,
        record_telemetry: bool = False,
    ) -> Tuple[List[Dict[str, Any]], FederatedAggregator]:
        """Execute a configured Fed-LCCF run with exact distributed-parity re-clustering timing."""
        logger.info(
            "Executing %s (%d rounds, E=%d, lr=%.4f, lr_decay=%.3f, gamma=%.2f, bias_gamma=%s, "
            "biases=%s, leiden=%s/%s, fedprox=%.4f, srv=%s, uc=%s, dp_sigma=%.4f)...",
            scenario_name, self.rounds, epochs_per_round, learning_rate, lr_decay, gamma,
            bias_gamma, use_biases, leiden_objective, leiden_resolution, fedprox_mu,
            server_optimizer, enable_user_community_bias, dp_noise_sigma,
        )
        shared_v0 = self._create_shared_seed_factors()
        models = self._init_client_models(
            shared_init_factors=shared_v0,
            dp_noise_sigma=dp_noise_sigma,
            dp_clip_norm=dp_clip_norm,
            dp_count_sigma=dp_count_sigma,
            use_biases=use_biases,
            lambda_anchor=lambda_anchor,
            enable_user_community_bias=enable_user_community_bias,
            fedprox_mu=fedprox_mu,
            lr_decay=lr_decay,
            reg_bu=self.reg_bu if use_biases else None,
            reg_bi=self.reg_bi if use_biases else None,
            learning_rate=learning_rate,
        )
        aggregator = FederatedAggregator(
            num_items=DEFAULT_NUM_ITEMS,
            latent_dim=self.latent_dim,
            gamma=gamma,
            gamma_decay=gamma_decay,
            random_state=self.seed,
            init_scale=self.init_scale,
            bias_gamma=bias_gamma,
            leiden_objective=leiden_objective,
            leiden_resolution=leiden_resolution,
            leiden_iterations=leiden_iterations,
            recluster_rounds=recluster_rounds,
            recluster_interval=recluster_interval,
            total_rounds=self.rounds,
            server_optimizer=server_optimizer,
            server_lr=server_lr,
            server_momentum=server_momentum,
        )
        records: List[Dict[str, Any]] = []

        if record_telemetry:
            legacy_bytes = len(
                json.dumps(
                    models[4].get_upload_payload_dict(1, 4, sparse=False, include_legacy_aliases=True)
                ).encode("utf-8")
            )
            dedup_bytes = len(
                json.dumps(
                    models[4].get_upload_payload_dict(1, 4, sparse=False, include_legacy_aliases=False)
                ).encode("utf-8")
            )
            sparse_payload = models[4].get_upload_payload_dict(1, 4, sparse=True)
            sparse_bytes = len(json.dumps(sparse_payload).encode("utf-8"))
            sparse_gzip_bytes = len(gzip.compress(json.dumps(sparse_payload).encode("utf-8")))

        pending_community_map: Optional[Dict[int, int]] = None
        pending_centroids: Optional[Dict[int, np.ndarray]] = None
        pending_bias_centroids: Optional[Dict[int, float]] = None

        for r in range(1, self.rounds + 1):
            t_start = time.time()

            # Strict parity with client_agent.py: apply Round r-1 community_map at start of Round r before fit()
            if pending_community_map is not None and pending_centroids is not None:
                for cid in range(1, 5):
                    models[cid].set_community_info(
                        community_map=pending_community_map,
                        centroids=pending_centroids,
                        activate_anchoring=True,
                        bias_centroids=pending_bias_centroids,
                    )

            uploads: Dict[int, Dict[str, Any]] = {}
            for cid in range(1, 5):
                u, i, ratings = self._cached_samples[cid]
                models[cid].fit(u, i, ratings, epochs=epochs_per_round, shuffle=True, round_num=r)
                uploads[cid] = models[cid].get_upload_payload_dict(round_num=r, client_id=cid, sparse=sparse_upload)

            global_factors = aggregator.aggregate_round(r, uploads)
            training_factors = aggregator.get_training_factors(r)
            global_biases = aggregator.get_global_biases(r) if use_biases else None
            training_biases = aggregator.get_training_biases(r) if use_biases else None

            for cid in range(1, 5):
                models[cid].set_global_factors(global_factors, item_biases=global_biases)
                t_fac = training_factors if training_factors is not None else global_factors
                models[cid].set_item_factors(t_fac)
                if use_biases and training_biases is not None:
                    models[cid].set_item_biases(training_biases)
                models[cid].set_proximal_reference(t_fac, training_biases if use_biases else None)

            if r >= 5 and aggregator.community_map is not None and aggregator.centroids is not None:
                pending_community_map = aggregator.community_map
                pending_centroids = aggregator.centroids
                pending_bias_centroids = aggregator.bias_centroids

            t_round = time.time() - t_start
            metrics = self.evaluator.evaluate_models(
                models,
                global_item_factors=global_factors,
                global_item_biases=global_biases,
                is_local_only=False,
            )
            row = self._format_round_row(scenario_name, r, metrics, t_round)
            records.append(row)
            logger.info(
                "%s [Phase %d Round %02d/%02d] Global RMSE: %.4f | Client 4 RMSE: %.4f | Time: %.2fs",
                scenario_name, aggregator.current_phase, r, self.rounds,
                metrics["global_rmse"], metrics["client_4_rmse"], t_round,
            )

        if record_telemetry and dp_noise_sigma == 0.0:
            meta = aggregator.clustering_metadata or {}
            self.ablation_telemetry["leiden_clustering"] = {
                "objective": meta.get("objective", leiden_objective),
                "resolution": meta.get("resolution", leiden_resolution),
                "num_communities": aggregator.num_communities,
                "modularity": round(float(meta.get("modularity", 0.0)), 4),
                "quality": round(float(meta.get("quality", 0.0)), 4),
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

        return records, aggregator

    def run_scenario_fed_lccf_old(self) -> List[Dict[str, Any]]:
        """
        Execute historical Fed-LCCF (old) baseline with its pinned configuration:
        epochs=1, gamma=2.0, gamma_decay=0.88, use_biases=False, leiden_objective="modularity",
        frozen Round-5 clustering, server_optimizer="fedavg", fedprox_mu=0.0, lr_decay=1.0.
        """
        records, _ = self._run_fed_lccf_configured(
            scenario_name="Fed-LCCF (old)",
            epochs_per_round=1,
            learning_rate=self.lr,
            gamma=2.0,
            bias_gamma=None,
            gamma_decay=0.88,
            use_biases=False,
            lambda_anchor=DEFAULT_LAMBDA_ANCHOR,
            enable_user_community_bias=True,
            fedprox_mu=0.0,
            lr_decay=1.0,
            leiden_objective="modularity",
            leiden_resolution=None,
            leiden_iterations=2,
            recluster_interval=None,
            recluster_rounds=None,
            server_optimizer="fedavg",
            server_lr=1.0,
            server_momentum=0.0,
            dp_noise_sigma=0.0,
            dp_clip_norm=None,
            record_telemetry=False,
        )
        return records

    def run_scenario_fed_lccf(
        self,
        dp_noise_sigma: float = 0.0,
        dp_clip_norm: Optional[float] = None,
        dp_count_sigma: float = 0.0,
        sparse_upload: bool = True,
        scenario_name: str = "Fed-LCCF",
        record_telemetry: bool = True,
    ) -> List[Dict[str, Any]]:
        """Execute Fed-LCCF (optimized) using the unified R1-R3 configuration."""
        records, _ = self._run_fed_lccf_configured(
            scenario_name=scenario_name,
            epochs_per_round=self.epochs,
            learning_rate=self.lr,
            gamma=self.gamma,
            bias_gamma=self.bias_gamma,
            gamma_decay=self.gamma_decay,
            use_biases=self.use_biases,
            lambda_anchor=self.lambda_anchor,
            enable_user_community_bias=self.enable_user_community_bias,
            fedprox_mu=self.fedprox_mu,
            lr_decay=self.lr_decay,
            leiden_objective=self.leiden_objective,
            leiden_resolution=self.leiden_resolution,
            leiden_iterations=self.leiden_iterations,
            recluster_interval=self.recluster_interval,
            recluster_rounds=self.recluster_rounds,
            server_optimizer=self.server_optimizer,
            server_lr=self.server_lr,
            server_momentum=self.server_momentum,
            dp_noise_sigma=dp_noise_sigma,
            dp_clip_norm=dp_clip_norm,
            dp_count_sigma=dp_count_sigma,
            sparse_upload=sparse_upload,
            record_telemetry=record_telemetry,
        )
        return records

    def run_centralized_baselines(self) -> Dict[str, Dict[str, Any]]:
        """Run Centralized LCCF (Base Paper) and Centralized Biased MF on the 80k/20k split."""
        logger.info("Executing Centralized LCCF (Base Paper: Tokala et al. 2026)...")
        clccf = CentralizedLCCFBaseline(
            latent_dim=self.latent_dim,
            init_scale=self.init_scale,
            seed=self.seed,
        )
        clccf_metrics = clccf.evaluate(self.data_dir, evaluator=self.evaluator)

        logger.info("Executing Centralized Biased MF...")
        cbmf = CentralizedBiasedMFBaseline(
            latent_dim=self.latent_dim,
            rounds=self.rounds,
            epochs_per_round=self.epochs,
            init_scale=self.init_scale,
            seed=self.seed,
        )
        cbmf_metrics = cbmf.evaluate(self.data_dir, evaluator=self.evaluator)

        return {
            "Centralized LCCF (Base Paper)": clccf_metrics,
            "Centralized Biased MF": cbmf_metrics,
        }

    def run_shrinkage_vs_buc_ablation(self) -> Dict[str, Dict[str, Any]]:
        """
        Execute the 4-variant ablation study isolating Leiden Shrinkage vs. B_{u,c}
        under the identical Biased MF + optimized FL backbone.
        """
        variants = [
            ("Backbone only", 0.0, 0.0, 0.0, False),
            ("Leiden Shrinkage only", self.gamma, self.bias_gamma, self.lambda_anchor, False),
            ("B_uc only", 0.0, 0.0, 0.0, True),
            ("Combined (Leiden Shrinkage + B_uc)", self.gamma, self.bias_gamma, self.lambda_anchor, True),
        ]
        results: Dict[str, Dict[str, Any]] = {}
        for label, g_val, bg_val, anch_val, use_uc in variants:
            t0 = time.time()
            recs, _ = self._run_fed_lccf_configured(
                scenario_name=label,
                epochs_per_round=self.epochs,
                learning_rate=self.lr,
                gamma=g_val,
                bias_gamma=bg_val,
                gamma_decay=self.gamma_decay,
                use_biases=True,
                lambda_anchor=anch_val,
                enable_user_community_bias=use_uc,
                fedprox_mu=self.fedprox_mu,
                lr_decay=self.lr_decay,
                leiden_objective=self.leiden_objective,
                leiden_resolution=self.leiden_resolution,
                leiden_iterations=self.leiden_iterations,
                recluster_interval=self.recluster_interval,
                recluster_rounds=self.recluster_rounds,
                server_optimizer=self.server_optimizer,
                server_lr=self.server_lr,
                server_momentum=self.server_momentum,
                dp_noise_sigma=0.0,
                dp_clip_norm=None,
                record_telemetry=False,
            )
            elapsed = time.time() - t0
            results[label] = self._summarize_final_metrics(recs[-1], elapsed)
        return results

    def run_dp_sweep(
        self,
        sigmas: Optional[List[float]] = None,
        clip_norm: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Execute Differential Privacy privacy-utility sweep across dp_sigma values."""
        sigma_list = list(sigmas) if sigmas is not None else list(DEFAULT_DP_SIGMA_SWEEP)
        eff_clip = self.dp_clip_norm if clip_norm is None else clip_norm
        sweep_results: List[Dict[str, Any]] = []
        for sigma in sigma_list:
            t0 = time.time()
            recs = self.run_scenario_fed_lccf(
                dp_noise_sigma=float(sigma),
                dp_clip_norm=eff_clip if float(sigma) > 0.0 else None,
                scenario_name=f"Fed-LCCF (dp_sigma={sigma:.3f})",
                record_telemetry=False,
            )
            elapsed = time.time() - t0
            summary = self._summarize_final_metrics(recs[-1], elapsed)
            summary["dp_sigma"] = float(sigma)
            summary["dp_clip_norm"] = float(eff_clip) if (float(sigma) > 0.0 and eff_clip is not None) else None
            sweep_results.append(summary)
        return sweep_results

    # --------------------------------------------------------------------------
    # End-to-End Execution Orchestration
    # --------------------------------------------------------------------------

    def run_all(self) -> List[Dict[str, Any]]:
        """
        Execute the 3 canonical CSV scenarios (Local Only, Vanilla FedAvg, Fed-LCCF)
        and return 60 backward-compatible rows for benchmark_results.csv.
        """
        all_records: List[Dict[str, Any]] = []
        t_total_start = time.time()

        rec_local = self.run_scenario_local_only()
        all_records.extend(rec_local)

        rec_fedavg = self.run_scenario_vanilla_fedavg()
        all_records.extend(rec_fedavg)

        rec_fedlccf = self.run_scenario_fed_lccf(scenario_name="Fed-LCCF", record_telemetry=True)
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
        return all_records

    def run_comprehensive_benchmark(
        self,
        dp_sigmas: Optional[List[float]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Execute the complete 7-model benchmark, 4-variant ablation study, and DP sweep.

        Returns
        -------
        Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]
            (legacy_60_records, full_records_all_7_models)
        """
        t_total_start = time.time()

        # 1. Centralized Baselines
        central_results = self.run_centralized_baselines()

        # 2. Iterative Federated / Local Models
        t0 = time.time()
        rec_local = self.run_scenario_local_only()
        t_local = time.time() - t0

        t0 = time.time()
        rec_vanilla = self.run_scenario_vanilla_fedavg()
        t_vanilla = time.time() - t0

        t0 = time.time()
        rec_biased_fedavg = self.run_scenario_biased_fedavg()
        t_biased = time.time() - t0

        t0 = time.time()
        rec_old = self.run_scenario_fed_lccf_old()
        t_old = time.time() - t0

        t0 = time.time()
        rec_opt_compat = self.run_scenario_fed_lccf(scenario_name="Fed-LCCF", record_telemetry=True)
        t_opt = time.time() - t0
        rec_opt_full = [{**r, "scenario": "Fed-LCCF (optimized)"} for r in rec_opt_compat]

        # 3. 4-Variant Shrinkage vs B_uc Ablation (reuse Combined from rec_opt_full)
        ablation = self.run_shrinkage_vs_buc_ablation()

        # 4. Differential Privacy Sweep
        dp_sweep = self.run_dp_sweep(sigmas=dp_sigmas)

        # Build backward-compatible 60 rows
        legacy_records: List[Dict[str, Any]] = []
        legacy_records.extend(rec_local)
        legacy_records.extend(rec_vanilla)
        legacy_records.extend(rec_opt_compat)

        # Build full 7-model CSV rows
        full_records: List[Dict[str, Any]] = []
        for c_name, c_metrics in central_results.items():
            full_records.append(
                self._format_round_row(
                    c_name,
                    self.rounds,
                    c_metrics,
                    c_metrics.get("runtime_seconds", 0.0),
                )
            )
        full_records.extend(rec_local)
        full_records.extend(rec_vanilla)
        full_records.extend(rec_biased_fedavg)
        full_records.extend(rec_old)
        full_records.extend(rec_opt_full)

        # Populate structured ablation_summary.json
        all_models_comparison: Dict[str, Any] = {}
        for c_name, c_metrics in central_results.items():
            all_models_comparison[c_name] = self._summarize_final_metrics(
                c_metrics, c_metrics.get("runtime_seconds", 0.0)
            )
            if "metadata" in c_metrics:
                all_models_comparison[c_name]["metadata"] = c_metrics["metadata"]

        for label, recs, dur in [
            ("Local Only", rec_local, t_local),
            ("Vanilla FedAvg", rec_vanilla, t_vanilla),
            ("Biased FedAvg", rec_biased_fedavg, t_biased),
            ("Fed-LCCF (old)", rec_old, t_old),
            ("Fed-LCCF (optimized)", rec_opt_full, t_opt),
        ]:
            all_models_comparison[label] = self._summarize_final_metrics(recs[-1], dur)

        total_time = time.time() - t_total_start
        self.ablation_telemetry["total_benchmark_runtime_seconds"] = round(total_time, 3)
        self.ablation_telemetry["optimized_hyperparameters"] = {
            "rounds": self.rounds,
            "epochs_per_round": self.epochs,
            "learning_rate": self.lr,
            "lr_decay": self.lr_decay,
            "init_scale": self.init_scale,
            "latent_dim": self.latent_dim,
            "gamma": self.gamma,
            "bias_gamma": self.bias_gamma,
            "gamma_decay": self.gamma_decay,
            "lambda_anchor": self.lambda_anchor,
            "fedprox_mu": self.fedprox_mu,
            "use_biases": self.use_biases,
            "enable_user_community_bias": self.enable_user_community_bias,
            "leiden_objective": self.leiden_objective,
            "leiden_resolution": self.leiden_resolution,
            "leiden_iterations": self.leiden_iterations,
            "recluster_interval": self.recluster_interval,
            "server_optimizer": self.server_optimizer,
            "server_lr": self.server_lr,
            "server_momentum": self.server_momentum,
        }
        self.ablation_telemetry["round_20_summary"] = {
            r["scenario"]: {
                "global_rmse": round(r["global_rmse"], 4),
                "global_mae": round(r["global_mae"], 4),
                "client_4_rmse": round(r["client_4_rmse"], 4),
                "client_4_mae": round(r["client_4_mae"], 4),
                "cold_item_rmse": round(r.get("cold_item_rmse", 0.0), 4),
                "rare_item_rmse": round(r.get("rare_item_rmse", 0.0), 4),
            }
            for r in (rec_local[-1], rec_vanilla[-1], rec_opt_compat[-1])
        }
        self.ablation_telemetry["all_models_comparison"] = all_models_comparison
        self.ablation_telemetry["shrinkage_vs_buc_ablation"] = ablation
        self.ablation_telemetry["differential_privacy_sweep"] = dp_sweep

        return legacy_records, full_records

    # --------------------------------------------------------------------------
    # Persistence & Visualization
    # --------------------------------------------------------------------------

    def save_csv(
        self,
        records: List[Dict[str, Any]],
        output_path: Union[str, Path],
        header: Optional[List[str]] = None,
    ) -> Path:
        """Export benchmark records to CSV strictly matching header."""
        out_p = Path(output_path).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = header or CSV_HEADER

        with open(out_p, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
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

        # Normalize scenario keys while supporting both legacy 3-model CSV and full 7-model CSV
        data: Dict[str, Dict[str, List[float]]] = {}
        central_refs: Dict[str, Tuple[float, float]] = {}

        for row in records:
            scen = row["scenario"]
            if scen.startswith("Centralized"):
                central_refs[scen] = (float(row["global_rmse"]), float(row["client_4_rmse"]))
                continue
            if scen not in data:
                data[scen] = {"rounds": [], "global_rmse": [], "client_4_rmse": []}
            data[scen]["rounds"].append(int(row["round"]))
            data[scen]["global_rmse"].append(float(row["global_rmse"]))
            data[scen]["client_4_rmse"].append(float(row["client_4_rmse"]))

        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.labelsize": 11.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "figure.titlesize": 14.5,
        })

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), dpi=300)

        styles = {
            "Local Only": {"color": "#6c757d", "linestyle": "--", "marker": "o", "label": "Local Only (Pure MF)"},
            "Vanilla FedAvg": {"color": "#1f77b4", "linestyle": "-", "marker": "s", "label": "Vanilla FedAvg (Pure MF)"},
            "Biased FedAvg": {"color": "#2ca02c", "linestyle": "-.", "marker": "D", "label": "Biased FedAvg"},
            "Fed-LCCF (old)": {"color": "#ff7f0e", "linestyle": ":", "marker": "v", "label": "Fed-LCCF (old, Pure MF)"},
            "Fed-LCCF": {"color": "#d62728", "linestyle": "-", "marker": "^", "label": "Fed-LCCF (optimized)"},
            "Fed-LCCF (optimized)": {"color": "#d62728", "linestyle": "-", "marker": "^", "label": "Fed-LCCF (optimized)"},
        }

        plot_order = [
            k for k in ("Local Only", "Vanilla FedAvg", "Biased FedAvg", "Fed-LCCF (old)", "Fed-LCCF (optimized)", "Fed-LCCF")
            if k in data and len(data[k]["rounds"]) > 0
        ]

        # Subplot 1: Global Test RMSE
        for scen in plot_order:
            st = styles[scen]
            ax1.plot(
                data[scen]["rounds"],
                data[scen]["global_rmse"],
                color=st["color"],
                linestyle=st["linestyle"],
                marker=st["marker"],
                markersize=4.5,
                linewidth=2.0,
                label=st["label"],
                alpha=0.9,
            )

        for c_name, (g_ref, _) in central_refs.items():
            c_col = "#9467bd" if "LCCF" in c_name else "#8c564b"
            ax1.axhline(y=g_ref, color=c_col, linestyle="--", linewidth=1.3, alpha=0.8, label=f"{c_name}: {g_ref:.4f}")

        ax1.axvline(x=5, color="#d62728", linestyle="--", linewidth=1.6, alpha=0.75, label="Leiden Activation (R5 -> R6)")
        ax1.set_title("Global Test RMSE Convergence (All 943 Users)", fontweight="bold", pad=12)
        ax1.set_xlabel("Communication Round", fontweight="bold")
        ax1.set_ylabel("Test Set RMSE", fontweight="bold")
        ax1.set_xticks(range(1, 21, 2))
        ax1.set_xlim(0.5, 22.5)
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(loc="upper right", framealpha=0.95, edgecolor="#cccccc")

        opt_key = "Fed-LCCF (optimized)" if "Fed-LCCF (optimized)" in data else ("Fed-LCCF" if "Fed-LCCF" in data else None)
        if opt_key and len(data[opt_key]["rounds"]) >= 20:
            ins1 = ax1.inset_axes([0.46, 0.30, 0.48, 0.34])
            for scen in [s for s in ("Vanilla FedAvg", "Biased FedAvg", "Fed-LCCF (old)", opt_key) if s in data]:
                st = styles[scen]
                ins1.plot(
                    data[scen]["rounds"][4:],
                    data[scen]["global_rmse"][4:],
                    color=st["color"],
                    linestyle=st["linestyle"],
                    marker=st["marker"],
                    markersize=3.0,
                    linewidth=1.5,
                )
            ins1.set_title("Zoom: Rounds 5–20 (Phase 3)", fontsize=8.5, fontweight="bold")
            ins1.set_xlim(4.8, 20.3)
            ins1.grid(True, linestyle=":", alpha=0.5)
            ins1.tick_params(labelsize=8)

        # Subplot 2: Client 4 Test RMSE
        for scen in plot_order:
            st = styles[scen]
            ax2.plot(
                data[scen]["rounds"],
                data[scen]["client_4_rmse"],
                color=st["color"],
                linestyle=st["linestyle"],
                marker=st["marker"],
                markersize=4.5,
                linewidth=2.0,
                label=st["label"],
                alpha=0.9,
            )

        for c_name, (_, c4_ref) in central_refs.items():
            c_col = "#9467bd" if "LCCF" in c_name else "#8c564b"
            ax2.axhline(y=c4_ref, color=c_col, linestyle="--", linewidth=1.3, alpha=0.8, label=f"{c_name}: {c4_ref:.4f}")

        ax2.axvline(x=5, color="#d62728", linestyle="--", linewidth=1.6, alpha=0.75, label="Leiden Activation (R5 -> R6)")
        ax2.set_title("Client 4 Test RMSE (Cold-Start Partition, 51.8% Missing Items)", fontweight="bold", pad=12)
        ax2.set_xlabel("Communication Round", fontweight="bold")
        ax2.set_ylabel("Client 4 Test Set RMSE", fontweight="bold")
        ax2.set_xticks(range(1, 21, 2))
        ax2.set_xlim(0.5, 22.5)
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend(loc="upper right", framealpha=0.95, edgecolor="#cccccc")

        if opt_key and len(data[opt_key]["rounds"]) >= 20:
            ins2 = ax2.inset_axes([0.46, 0.30, 0.48, 0.34])
            for scen in [s for s in ("Vanilla FedAvg", "Biased FedAvg", "Fed-LCCF (old)", opt_key) if s in data]:
                st = styles[scen]
                ins2.plot(
                    data[scen]["rounds"][4:],
                    data[scen]["client_4_rmse"][4:],
                    color=st["color"],
                    linestyle=st["linestyle"],
                    marker=st["marker"],
                    markersize=3.0,
                    linewidth=1.5,
                )
            ins2.set_title("Zoom: Client 4 Rounds 5–20", fontsize=8.5, fontweight="bold")
            ins2.set_xlim(4.8, 20.3)
            ins2.grid(True, linestyle=":", alpha=0.5)
            ins2.tick_params(labelsize=8)

        fig.suptitle(
            "Fed-LCCF Comparative Evaluation: Convergence Across 20 Rounds (MovieLens 100K)",
            fontsize=14.5,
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
        prog="python -m orchestrator.benchmark",
        description="Fed-LCCF Comparative Benchmark, Ablation & Convergence Plotter",
    )
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help="Number of rounds (default: 20)")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Local epochs per round (default: 5)")
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE, help="Learning rate (default: 0.01)")
    parser.add_argument("--lr-decay", type=float, default=DEFAULT_OPT_LR_DECAY, help="LR decay factor per round (default: 0.89)")
    parser.add_argument("--latent-dim", type=int, default=DEFAULT_LATENT_DIM, help="Latent dim d (default: 32)")
    parser.add_argument("--gamma", type=float, default=DEFAULT_BENCHMARK_GAMMA, help="Phase 3 shrinkage gamma (default: 10.0)")
    parser.add_argument("--bias-gamma", type=float, default=DEFAULT_OPT_BIAS_GAMMA, help="Phase 3 bias shrinkage gamma (default: 4.0)")
    parser.add_argument("--fedprox-mu", type=float, default=DEFAULT_OPT_FEDPROX_MU, help="FedProx penalty mu (default: 0.02)")
    parser.add_argument("--leiden-objective", type=str, default=DEFAULT_OPT_LEIDEN_OBJECTIVE, choices=["modularity", "rb", "cpm"])
    parser.add_argument("--leiden-resolution", type=float, default=DEFAULT_OPT_LEIDEN_RESOLUTION)
    parser.add_argument("--server-optimizer", type=str, default=DEFAULT_OPT_SERVER_OPTIMIZER, choices=["fedavg", "fedavgm", "fedadam"])
    parser.add_argument("--server-momentum", type=float, default=DEFAULT_OPT_SERVER_MOMENTUM)
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--data-dir", type=str, default=None, help="Directory containing client SQLite databases")
    parser.add_argument("--output-csv", type=str, default=None, help="Output CSV path (default: benchmark_results.csv)")
    parser.add_argument("--output-full-csv", type=str, default=None, help="Output 7-model CSV path (default: benchmark_full_results.csv)")
    parser.add_argument("--output-plot", type=str, default=None, help="Output PNG plot path (default: convergence_plot.png)")
    parser.add_argument("--legacy-only", action="store_true", help="Run only the 3-scenario run_all() instead of the full 7-model + ablation + DP suite")
    parser.add_argument("--skip-plot", action="store_true", help="Skip generating the PNG plot")
    parser.add_argument("--plot-only", action="store_true", help="Re-generate plot from existing CSV without re-running training")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)

    prototype_dir = _PROTOTYPE_DIR
    csv_path = Path(args.output_csv).resolve() if args.output_csv else prototype_dir / "benchmark_results.csv"
    full_csv_path = (
        Path(args.output_full_csv).resolve()
        if args.output_full_csv
        else csv_path.parent / "benchmark_full_results.csv"
    )
    plot_path = Path(args.output_plot).resolve() if args.output_plot else prototype_dir / "convergence_plot.png"
    ablation_path = csv_path.parent / "ablation_summary.json"

    if args.plot_only:
        source_csv = full_csv_path if full_csv_path.exists() else csv_path
        if not source_csv.exists():
            raise FileNotFoundError(f"Cannot generate plot, CSV missing at: {source_csv}")
        BenchmarkRunner.plot_from_csv(source_csv, plot_path)
        print(f"[+] Re-generated 300 DPI convergence plot from {source_csv}: {plot_path}")
        return 0

    runner = BenchmarkRunner(
        data_dir=args.data_dir,
        rounds=args.rounds,
        epochs_per_round=args.epochs,
        learning_rate=args.lr,
        lr_decay=args.lr_decay,
        latent_dim=args.latent_dim,
        gamma=args.gamma,
        bias_gamma=args.bias_gamma,
        fedprox_mu=args.fedprox_mu,
        leiden_objective=args.leiden_objective,
        leiden_resolution=args.leiden_resolution,
        server_optimizer=args.server_optimizer,
        server_momentum=args.server_momentum,
        seed=args.seed,
    )

    if args.legacy_only:
        records = runner.run_all()
        runner.save_csv(records, csv_path)
        runner.save_ablation_summary(ablation_path)
        plot_records = records
    else:
        legacy_records, full_records = runner.run_comprehensive_benchmark()
        runner.save_csv(legacy_records, csv_path, header=CSV_HEADER)
        runner.save_csv(full_records, full_csv_path, header=FULL_CSV_HEADER)
        runner.save_ablation_summary(ablation_path)
        print(f"[+] Saved full 7-model CSV: {full_csv_path} ({len(full_records)} rows)")
        plot_records = full_records

    print(f"[+] Saved benchmark CSV: {csv_path}")
    print(f"[+] Saved ablation telemetry JSON: {ablation_path}")

    if not args.skip_plot:
        runner.plot_convergence(plot_records, plot_path)
        print(f"[+] Saved 300 DPI convergence plot: {plot_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
