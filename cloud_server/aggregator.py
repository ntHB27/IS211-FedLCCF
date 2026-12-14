"""
Federated Aggregator for Fed-LCCF Cloud Server.

Implements the complete 3-phase federated aggregation lifecycle across 20 communication rounds:
1. Phase 1 (Rounds 1–5): Count-weighted Vanilla FedAvg:
     V_i^(t) = (sum_{k=1}^K n_{k,i} * V_{k,i}) / (sum_{k=1}^K n_{k,i})
   For unobserved items across all clients (N_i == 0): V_i^(t) = V_i^(t-1).

2. Phase 2 (Post-Round 5 Transition):
   Triggered immediately upon completion of Round 5 aggregation:
   Executes mean-centered item-space Leiden community detection on V^(5),
   extracts community map C(i) and community centroids mu_c, anchors globally
   unobserved items to their community centroids, and transitions to Phase 3.

3. Phase 3 (Rounds 6–20): Non-Compounding Empirical Bayes Community Shrinkage:
   Applies posterior shrinkage with decaying parameter gamma_t = gamma * decay^(t-6):
     v_i^(t) = [N_i / (N_i + gamma_t)] * v_i_raw + [gamma_t / (N_i + gamma_t)] * mu_{C(i)}
   For unobserved items (N_i == 0): v_i^(t) = mu_{C(i)}.
   Maintains uncompounded training_factors alongside posterior global_factors so
   iterative client SGD does not suffer 15-round exponential shrinkage collapse.
   Supports both dense and sparse client factor uploads.
"""

import logging
import threading
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import numpy as np

from cloud_server.leiden_engine import (
    DEFAULT_K_NEIGHBORS,
    DEFAULT_LATENT_DIM,
    DEFAULT_LEIDEN_ITERATIONS,
    DEFAULT_LEIDEN_OBJECTIVE,
    DEFAULT_NUM_ITEMS,
    DEFAULT_RANDOM_SEED,
    LeidenClusteringEngine,
)

logger = logging.getLogger("fedlccf.aggregator")

DEFAULT_INIT_SCALE = 0.01
DEFAULT_GAMMA = 10.0
DEFAULT_GAMMA_DECAY = 0.88
DEFAULT_SERVER_OPTIMIZER = "fedavg"
SUPPORTED_SERVER_OPTIMIZERS = ("fedavg", "fedavgm", "fedadam")
DEFAULT_SERVER_LR_MAP: Dict[str, float] = {
    "fedavg": 1.0,
    "fedavgm": 1.0,
    "fedadam": 0.02,
}
DEFAULT_SERVER_MOMENTUM = 0.9
DEFAULT_SERVER_BETA1 = 0.9
DEFAULT_SERVER_BETA2 = 0.99
DEFAULT_SERVER_TAU = 1e-3

FORBIDDEN_PRIVATE_KEYS: FrozenSet[str] = frozenset({
    "user_factors",
    "_user_factors",
    "U",
    "u",
    "user",
    "users",
    "user_matrix",
    "user_biases",
    "_user_biases",
    "b_u",
    "global_bias",
    "mu",
    "user_community_bias",
    "_user_community_bias",
    "B_uc",
})

PHASE_WARMUP = 1            # Rounds 1-5 (Vanilla FedAvg)
PHASE_LEIDEN_TRANSITION = 2 # Post-Round 5 (Leiden Clustering)
PHASE_SHRINKAGE = 3         # Rounds 6-20 (Community Shrinkage)


class FederatedAggregator:
    """
    Core federated aggregation engine managing factors, biases, phases,
    server optimizers, dynamic Leiden re-clustering, and community shrinkage.
    """

    def __init__(
        self,
        num_items: int = DEFAULT_NUM_ITEMS,
        latent_dim: int = DEFAULT_LATENT_DIM,
        gamma: float = DEFAULT_GAMMA,
        gamma_decay: float = DEFAULT_GAMMA_DECAY,
        random_state: int = DEFAULT_RANDOM_SEED,
        leiden_k: int = DEFAULT_K_NEIGHBORS,
        init_scale: Optional[float] = DEFAULT_INIT_SCALE,
        bias_gamma: Optional[float] = None,
        leiden_objective: str = DEFAULT_LEIDEN_OBJECTIVE,
        leiden_resolution: Optional[float] = None,
        leiden_iterations: int = DEFAULT_LEIDEN_ITERATIONS,
        recluster_rounds: Optional[List[int]] = None,
        recluster_interval: Optional[int] = None,
        total_rounds: Optional[int] = None,
        server_optimizer: str = DEFAULT_SERVER_OPTIMIZER,
        server_lr: Optional[float] = None,
        server_momentum: float = DEFAULT_SERVER_MOMENTUM,
        server_beta1: float = DEFAULT_SERVER_BETA1,
        server_beta2: float = DEFAULT_SERVER_BETA2,
        server_tau: float = DEFAULT_SERVER_TAU,
    ) -> None:
        if num_items <= 0:
            raise ValueError(f"num_items must be positive; got {num_items}")
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive; got {latent_dim}")
        if gamma < 0:
            raise ValueError(f"gamma must be non-negative; got {gamma}")

        resolved_init_scale = DEFAULT_INIT_SCALE if init_scale is None else float(init_scale)
        if resolved_init_scale <= 0.0:
            raise ValueError(f"init_scale must be positive; got {resolved_init_scale}")

        resolved_bias_gamma = float(gamma) if bias_gamma is None else float(bias_gamma)
        if resolved_bias_gamma < 0.0:
            raise ValueError(f"bias_gamma must be non-negative; got {resolved_bias_gamma}")

        norm_optimizer = str(server_optimizer).strip().lower()
        if norm_optimizer not in SUPPORTED_SERVER_OPTIMIZERS:
            raise ValueError(
                f"Unsupported server_optimizer {server_optimizer!r}; expected one of {SUPPORTED_SERVER_OPTIMIZERS}"
            )

        resolved_server_lr = (
            DEFAULT_SERVER_LR_MAP[norm_optimizer] if server_lr is None else float(server_lr)
        )
        if resolved_server_lr <= 0.0:
            raise ValueError(f"server_lr must be positive; got {resolved_server_lr}")

        if recluster_interval is not None and int(recluster_interval) <= 0:
            raise ValueError(f"recluster_interval must be positive; got {recluster_interval}")
        if total_rounds is not None and int(total_rounds) <= 0:
            raise ValueError(f"total_rounds must be positive; got {total_rounds}")

        self.num_items = int(num_items)
        self.latent_dim = int(latent_dim)
        self.gamma = float(gamma)
        self.bias_gamma = resolved_bias_gamma
        self.gamma_decay = float(gamma_decay)
        self.random_state = int(random_state)
        self.leiden_k = int(leiden_k)
        self.init_scale = resolved_init_scale

        self.recluster_rounds: Optional[List[int]] = (
            sorted({int(r) for r in recluster_rounds}) if recluster_rounds is not None else None
        )
        self._recluster_rounds_set = set(self.recluster_rounds) if self.recluster_rounds is not None else set()
        self.recluster_interval: Optional[int] = (
            int(recluster_interval) if recluster_interval is not None else None
        )
        self.total_rounds: Optional[int] = int(total_rounds) if total_rounds is not None else None

        self.server_optimizer = norm_optimizer
        self.server_lr = resolved_server_lr
        self.server_momentum = float(server_momentum)
        self.server_beta1 = float(server_beta1)
        self.server_beta2 = float(server_beta2)
        self.server_tau = float(server_tau)

        self._lock = threading.RLock()

        self.leiden_engine = LeidenClusteringEngine(
            k_neighbors=self.leiden_k,
            seed=self.random_state,
            num_items=self.num_items,
            latent_dim=self.latent_dim,
            objective=leiden_objective,
            resolution=leiden_resolution,
            n_iterations=leiden_iterations,
        )

        # Seed global factors for Round 0: reproducible Gaussian N(0, init_scale^2)
        rng = np.random.RandomState(self.random_state)
        self._initial_seed_factors = rng.normal(
            0.0, self.init_scale, (self.num_items, self.latent_dim)
        ).astype(np.float32)
        self._initial_seed_biases = np.zeros(self.num_items, dtype=np.float32)

        # Active state
        self._global_factors = self._initial_seed_factors.copy()
        self._raw_factors = self._initial_seed_factors.copy()
        self._global_biases = self._initial_seed_biases.copy()
        self._raw_biases = self._initial_seed_biases.copy()
        self._current_round = 0
        self._current_phase = PHASE_WARMUP

        # Server optimizer state
        self._server_step = 0
        self._m_factors = np.zeros((self.num_items, self.latent_dim), dtype=np.float32)
        self._v_factors = np.zeros((self.num_items, self.latent_dim), dtype=np.float32)
        self._m_biases = np.zeros(self.num_items, dtype=np.float32)
        self._v_biases = np.zeros(self.num_items, dtype=np.float32)

        # History: round_num -> np.ndarray / bool
        self._factors_history: Dict[int, np.ndarray] = {0: self._initial_seed_factors.copy()}
        self._training_factors_history: Dict[int, np.ndarray] = {0: self._initial_seed_factors.copy()}
        self._biases_history: Dict[int, np.ndarray] = {0: self._initial_seed_biases.copy()}
        self._training_biases_history: Dict[int, np.ndarray] = {0: self._initial_seed_biases.copy()}
        self._has_biases_history: Dict[int, bool] = {0: False}

        # Community artifacts generated after Round 5 (and updated on re-cluster rounds)
        self._community_map: Optional[Dict[int, int]] = None
        self._centroids: Optional[Dict[int, np.ndarray]] = None
        self._bias_centroids: Optional[Dict[int, float]] = None
        self._num_communities: Optional[int] = None
        self._clustering_metadata: Optional[Dict[str, Any]] = None
        # Aggregated per-item interaction counts from the latest round (public popularity signal)
        self._item_popularity: np.ndarray = np.zeros(self.num_items, dtype=np.float32)

    # --------------------------------------------------------------------------
    # Factor Retrieval & State Inspection
    # --------------------------------------------------------------------------

    @property
    def current_round(self) -> int:
        """Current highest aggregated round."""
        with self._lock:
            return self._current_round

    @property
    def current_phase(self) -> int:
        """Current protocol phase (1: Warmup, 2: Leiden Transition, 3: Shrinkage)."""
        with self._lock:
            return self._current_phase

    @property
    def community_map(self) -> Optional[Dict[int, int]]:
        """Community map mapping item_id -> community_id, or None if not yet computed."""
        with self._lock:
            return self._community_map

    @property
    def centroids(self) -> Optional[Dict[int, np.ndarray]]:
        """Community centroids mapping community_id -> mu_c, or None if not yet computed."""
        with self._lock:
            return self._centroids

    @property
    def bias_centroids(self) -> Optional[Dict[int, float]]:
        """Community bias centroids mapping community_id -> mu_c^b, or None if unavailable."""
        with self._lock:
            return self._bias_centroids

    @property
    def server_step(self) -> int:
        """Current server optimizer step count."""
        with self._lock:
            return self._server_step

    @property
    def num_communities(self) -> Optional[int]:
        """Total number of detected Leiden communities."""
        with self._lock:
            return self._num_communities

    @property
    def clustering_metadata(self) -> Optional[Dict[str, Any]]:
        """Detailed Leiden clustering metadata (modularity, sizes, etc.)."""
        with self._lock:
            return self._clustering_metadata

    @property
    def item_popularity(self) -> np.ndarray:
        """Total interaction counts per item summed across clients in the latest round."""
        with self._lock:
            return self._item_popularity.copy()

    def get_global_factors(self, round_num: Optional[int] = None) -> Optional[np.ndarray]:
        """Get a copy of global posterior item factors for round_num (or current round)."""
        with self._lock:
            if round_num is None:
                return self._global_factors.copy()
            target = int(round_num)
            factors = self._factors_history.get(target)
            return factors.copy() if factors is not None else None

    def get_training_factors(self, round_num: Optional[int] = None) -> Optional[np.ndarray]:
        """
        Get uncompounded federated item factors for initializing the next client SGD round
        (observed items carry unshrunk empirical mean; globally unobserved items carry centroid).
        """
        with self._lock:
            if round_num is None:
                return self._raw_factors.copy()
            target = int(round_num)
            factors = self._training_factors_history.get(target)
            return factors.copy() if factors is not None else None

    def get_global_biases(self, round_num: Optional[int] = None) -> Optional[np.ndarray]:
        """Get a copy of global posterior item biases for round_num (or current round)."""
        with self._lock:
            if round_num is None:
                return self._global_biases.copy()
            target = int(round_num)
            biases = self._biases_history.get(target)
            return biases.copy() if biases is not None else None

    def get_training_biases(self, round_num: Optional[int] = None) -> Optional[np.ndarray]:
        """Get uncompounded federated item biases for initializing the next client SGD round."""
        with self._lock:
            if round_num is None:
                return self._raw_biases.copy()
            target = int(round_num)
            biases = self._training_biases_history.get(target)
            return biases.copy() if biases is not None else None

    def has_round(self, round_num: int) -> bool:
        """Check whether factors exist for round_num."""
        with self._lock:
            return int(round_num) in self._factors_history

    def has_biases(self, round_num: int) -> bool:
        """Check whether round_num included client item bias updates."""
        with self._lock:
            return bool(self._has_biases_history.get(int(round_num), False))

    def get_phase_for_round(self, round_num: int) -> int:
        """Determine canonical phase identifier for round_num."""
        with self._lock:
            r = int(round_num)
            if r <= 4:
                return PHASE_WARMUP
            elif r == 5:
                return PHASE_LEIDEN_TRANSITION if self._community_map is not None else PHASE_WARMUP
            else:
                return PHASE_SHRINKAGE

    def get_factors_payload_dict(
        self,
        round_num: int,
        include_legacy_aliases: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """
        Build the dictionary structure for HTTP GET /api/v1/fl/get_global_factors/{round}.
        """
        with self._lock:
            r = int(round_num)
            if r not in self._factors_history:
                return None

            factors = self._factors_history[r]
            v_list = factors.tolist()
            phase = self.get_phase_for_round(r)
            round_has_biases = bool(self._has_biases_history.get(r, False))

            payload: Dict[str, Any] = {
                "round": r,
                "phase": phase,
                "global_factors": v_list,
            }
            if include_legacy_aliases:
                payload["factors"] = v_list

            if round_has_biases:
                b_arr = self._biases_history.get(r)
                if b_arr is not None:
                    payload["global_biases"] = b_arr.tolist()

            # Include community information on transition round (r == 5) and Phase 3
            if self._community_map is not None and self._centroids is not None and r >= 5:
                payload["community_map"] = {str(k): int(v) for k, v in self._community_map.items()}
                payload["centroids"] = {str(k): v.tolist() for k, v in self._centroids.items()}
                payload["num_communities"] = self._num_communities
                payload["leiden_objective"] = self.leiden_engine.objective
                payload["leiden_resolution"] = float(self.leiden_engine.effective_resolution)
                train_fac = self._training_factors_history.get(r)
                if train_fac is not None:
                    payload["training_factors"] = train_fac.tolist()

                if round_has_biases:
                    train_b = self._training_biases_history.get(r)
                    if train_b is not None:
                        payload["training_biases"] = train_b.tolist()
                    if self._bias_centroids is not None:
                        payload["bias_centroids"] = {
                            str(k): float(v) for k, v in self._bias_centroids.items()
                        }

            return payload

    # --------------------------------------------------------------------------
    # Aggregation Execution (Dense & Sparse Uploads)
    # --------------------------------------------------------------------------

    def _should_recluster(self, round_num: int) -> bool:
        """Determine whether dynamic re-clustering should run on Phase 3 round_num."""
        r = int(round_num)
        if r <= 5:
            return False
        if self.total_rounds is not None and r >= self.total_rounds:
            return False
        if self.recluster_rounds is not None:
            return r in self._recluster_rounds_set
        if self.recluster_interval is not None:
            return (r - 5) % self.recluster_interval == 0
        return False

    def _apply_server_optimizer(
        self,
        raw_mean: np.ndarray,
        prev_raw: np.ndarray,
        observed_mask: np.ndarray,
        m_buf: np.ndarray,
        v_buf: np.ndarray,
    ) -> np.ndarray:
        """
        Apply configured server optimizer (fedavg, fedavgm, fedadam) on observed items.
        Mutates m_buf / v_buf in place for observed items.
        """
        out = prev_raw.copy()
        if not np.any(observed_mask):
            return out

        obs_mean = raw_mean[observed_mask]
        obs_prev = prev_raw[observed_mask]
        delta = obs_mean - obs_prev

        if self.server_optimizer == "fedavg":
            if self.server_lr == 1.0:
                out[observed_mask] = obs_mean
            else:
                out[observed_mask] = obs_prev + self.server_lr * delta
        elif self.server_optimizer == "fedavgm":
            m_obs = self.server_momentum * m_buf[observed_mask] + delta
            m_buf[observed_mask] = m_obs
            out[observed_mask] = obs_prev + self.server_lr * m_obs
        elif self.server_optimizer == "fedadam":
            t = max(1, int(self._server_step))
            b1 = self.server_beta1
            b2 = self.server_beta2
            m_obs = b1 * m_buf[observed_mask] + (1.0 - b1) * delta
            v_obs = b2 * v_buf[observed_mask] + (1.0 - b2) * (delta ** 2)
            m_buf[observed_mask] = m_obs
            v_buf[observed_mask] = v_obs
            m_hat = m_obs / (1.0 - (b1 ** t))
            v_hat = v_obs / (1.0 - (b2 ** t))
            out[observed_mask] = obs_prev + self.server_lr * m_hat / (np.sqrt(v_hat) + self.server_tau)
        else:
            raise ValueError(f"Unsupported server_optimizer: {self.server_optimizer!r}")

        return out.astype(np.float32)

    def _parse_client_upload(
        self,
        client_id: int,
        upload_data: Any,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Extract item factors, interaction counts, and optional item biases
        from a dense or sparse client upload object while enforcing rating-only privacy.
        """
        if hasattr(upload_data, "model_dump"):
            data = upload_data.model_dump()
        elif hasattr(upload_data, "dict"):
            data = upload_data.dict()
        elif isinstance(upload_data, dict):
            data = upload_data
        else:
            raise TypeError(f"Unsupported upload data type: {type(upload_data)}")

        forbidden = set(data.keys()) & FORBIDDEN_PRIVATE_KEYS
        if forbidden:
            raise ValueError(
                f"Privacy violation in client {client_id} upload: forbidden user-level field(s) {sorted(forbidden)}"
            )

        # Support sparse upload payload (observed_indices + sparse_item_factors + sparse_item_counts)
        if data.get("is_sparse") or (
            data.get("observed_indices") is not None and data.get("sparse_item_factors") is not None
        ):
            obs_idx = np.asarray(data["observed_indices"], dtype=np.int32)
            sp_factors = np.asarray(data["sparse_item_factors"], dtype=np.float32)
            sp_counts = np.asarray(data["sparse_item_counts"], dtype=np.float32)

            if len(obs_idx) != len(sp_factors) or len(obs_idx) != len(sp_counts):
                raise ValueError(f"Client {client_id} sparse upload length mismatch")
            if len(obs_idx) > 0 and sp_factors.shape[1] != self.latent_dim:
                raise ValueError(
                    f"Client {client_id} invalid sparse latent dim {sp_factors.shape[1]}; expected {self.latent_dim}"
                )

            factors = np.zeros((self.num_items, self.latent_dim), dtype=np.float32)
            counts = np.zeros(self.num_items, dtype=np.float32)
            if len(obs_idx) > 0:
                factors[obs_idx] = sp_factors
                counts[obs_idx] = sp_counts

            biases: Optional[np.ndarray] = None
            sp_biases_raw = data.get("sparse_item_biases")
            if sp_biases_raw is not None:
                sp_biases = np.asarray(sp_biases_raw, dtype=np.float32)
                if len(sp_biases) != len(obs_idx):
                    raise ValueError(f"Client {client_id} sparse_item_biases length mismatch")
                biases = np.zeros(self.num_items, dtype=np.float32)
                if len(obs_idx) > 0:
                    biases[obs_idx] = sp_biases
            elif data.get("item_biases") is not None:
                biases = np.asarray(data["item_biases"], dtype=np.float32)
                if biases.shape != (self.num_items,):
                    raise ValueError(
                        f"Client {client_id} invalid item_biases shape {biases.shape}; expected ({self.num_items},)"
                    )

            return factors, counts, biases

        raw_factors = data.get("item_factors")
        if raw_factors is None:
            raw_factors = data.get("factors")
        if raw_factors is None:
            raise KeyError(f"Client {client_id} upload missing 'item_factors' or 'factors'")

        raw_counts = data.get("item_counts")
        if raw_counts is None:
            raw_counts = data.get("counts")
        if raw_counts is None:
            raise KeyError(f"Client {client_id} upload missing 'item_counts' or 'counts'")

        factors = np.asarray(raw_factors, dtype=np.float32)
        counts = np.asarray(raw_counts, dtype=np.float32)

        if factors.shape != (self.num_items, self.latent_dim):
            raise ValueError(
                f"Client {client_id} invalid factor shape {factors.shape}; expected ({self.num_items}, {self.latent_dim})"
            )
        if counts.shape != (self.num_items,):
            raise ValueError(
                f"Client {client_id} invalid counts shape {counts.shape}; expected ({self.num_items},)"
            )

        biases = None
        raw_biases = data.get("item_biases")
        if raw_biases is not None:
            biases = np.asarray(raw_biases, dtype=np.float32)
            if biases.shape != (self.num_items,):
                raise ValueError(
                    f"Client {client_id} invalid item_biases shape {biases.shape}; expected ({self.num_items},)"
                )

        return factors, counts, biases

    def aggregate_round(
        self,
        round_num: int,
        client_uploads: Dict[int, Any],
    ) -> np.ndarray:
        """
        Aggregate client item factor (and optional item bias) uploads for round_num
        and update server state.
        """
        with self._lock:
            r = int(round_num)
            if len(client_uploads) == 0:
                raise ValueError(f"Cannot aggregate round {r} with 0 client uploads")

            factors_list: List[np.ndarray] = []
            counts_list: List[np.ndarray] = []
            biases_list: List[Optional[np.ndarray]] = []

            for cid in sorted(client_uploads.keys()):
                f, c, b = self._parse_client_upload(cid, client_uploads[cid])
                factors_list.append(f)
                counts_list.append(c)
                biases_list.append(b)

            K = len(factors_list)
            all_factors = np.stack(factors_list, axis=0)
            all_counts = np.stack(counts_list, axis=0)

            total_counts = np.sum(all_counts, axis=0)
            observed_mask = total_counts > 0.0
            self._item_popularity = total_counts.astype(np.float32).copy()

            prev_factors = self._global_factors.copy()
            prev_raw = self._raw_factors.copy()
            prev_biases = self._global_biases.copy()
            prev_raw_biases = self._raw_biases.copy()

            self._server_step += 1

            weighted_sum = np.sum(all_counts[:, :, None] * all_factors, axis=0)

            raw_empirical_mean = np.zeros_like(prev_factors)
            raw_empirical_mean[observed_mask] = weighted_sum[observed_mask] / total_counts[observed_mask, None]
            raw_empirical_mean[~observed_mask] = prev_raw[~observed_mask]

            opt_factors = self._apply_server_optimizer(
                raw_mean=raw_empirical_mean,
                prev_raw=prev_raw,
                observed_mask=observed_mask,
                m_buf=self._m_factors,
                v_buf=self._v_factors,
            )

            # Optional item bias aggregation
            round_has_biases = any(b is not None for b in biases_list)
            bias_total_counts = np.zeros(self.num_items, dtype=np.float32)
            bias_obs_mask = np.zeros(self.num_items, dtype=bool)
            opt_biases = prev_raw_biases.copy()

            if round_has_biases:
                bias_arrays = []
                bias_counts_arrays = []
                for b, c in zip(biases_list, counts_list):
                    if b is not None:
                        bias_arrays.append(b)
                        bias_counts_arrays.append(c)
                all_b = np.stack(bias_arrays, axis=0)
                all_bc = np.stack(bias_counts_arrays, axis=0)
                bias_total_counts = np.sum(all_bc, axis=0)
                bias_obs_mask = bias_total_counts > 0.0

                bias_weighted_sum = np.sum(all_bc * all_b, axis=0)
                raw_bias_mean = np.zeros_like(prev_biases)
                raw_bias_mean[bias_obs_mask] = bias_weighted_sum[bias_obs_mask] / bias_total_counts[bias_obs_mask]
                raw_bias_mean[~bias_obs_mask] = prev_raw_biases[~bias_obs_mask]

                opt_biases = self._apply_server_optimizer(
                    raw_mean=raw_bias_mean,
                    prev_raw=prev_raw_biases,
                    observed_mask=bias_obs_mask,
                    m_buf=self._m_biases,
                    v_buf=self._v_biases,
                )

            # ------------------------------------------------------------------
            # Phase 1: Warmup Vanilla FedAvg (Rounds 1-5)
            # ------------------------------------------------------------------
            if r <= 5:
                self._current_phase = PHASE_WARMUP
                new_factors = np.zeros_like(prev_factors)
                new_factors[observed_mask] = opt_factors[observed_mask]
                new_factors[~observed_mask] = prev_factors[~observed_mask]

                self._global_factors = new_factors.astype(np.float32)
                self._raw_factors = self._global_factors.copy()

                if round_has_biases:
                    new_biases = np.zeros_like(prev_biases)
                    new_biases[bias_obs_mask] = opt_biases[bias_obs_mask]
                    new_biases[~bias_obs_mask] = prev_biases[~bias_obs_mask]
                    self._global_biases = new_biases.astype(np.float32)
                    self._raw_biases = self._global_biases.copy()

                # --------------------------------------------------------------
                # Phase 2 Transition Post-Round 5: Mean-Centered Leiden Clustering
                # --------------------------------------------------------------
                if r == 5:
                    logger.info("Triggering Phase 2 Leiden Community Detection on Round 5 factors...")
                    clustering_res = self.leiden_engine.detect_communities(
                        self._global_factors,
                        center_for_similarity=True,
                        observed_mask=observed_mask,
                    )
                    self._community_map = clustering_res["community_map"]
                    self._centroids = clustering_res["centroids"]
                    self._num_communities = clustering_res["num_communities"]
                    self._clustering_metadata = clustering_res
                    self._current_phase = PHASE_LEIDEN_TRANSITION

                    if round_has_biases:
                        self._bias_centroids = self.leiden_engine.compute_bias_centroids(
                            self._raw_biases,
                            self._community_map,
                            observed_mask=bias_obs_mask,
                        )

                    # Anchor globally unobserved items immediately to their community centroids
                    if np.any(~observed_mask):
                        for item_id in np.where(~observed_mask)[0]:
                            comm_id = self._community_map.get(int(item_id), 0)
                            self._global_factors[item_id] = self._centroids[comm_id]
                            self._raw_factors[item_id] = self._centroids[comm_id]

                    if round_has_biases and self._bias_centroids is not None and np.any(~bias_obs_mask):
                        for item_id in np.where(~bias_obs_mask)[0]:
                            comm_id = self._community_map.get(int(item_id), 0)
                            c_b = float(self._bias_centroids[comm_id])
                            self._global_biases[item_id] = c_b
                            self._raw_biases[item_id] = c_b

                    logger.info(
                        "Phase 2 Complete [%s res=%.4f]: Discovered %d item communities (Modularity: %.4f, Quality: %.4f). Ready for Phase 3 shrinkage.",
                        self.leiden_engine.objective,
                        self.leiden_engine.effective_resolution,
                        self._num_communities,
                        clustering_res["modularity"],
                        clustering_res["quality"],
                    )

                self._factors_history[r] = self._global_factors.copy()
                self._training_factors_history[r] = self._raw_factors.copy()
                self._biases_history[r] = self._global_biases.copy()
                self._training_biases_history[r] = self._raw_biases.copy()
                self._has_biases_history[r] = round_has_biases
                self._current_round = r

                logger.info(
                    "Aggregated Round %d [%s/%s] across %d clients. Observed items: %d/%d",
                    r,
                    "Phase 2 Leiden" if r == 5 else "Phase 1 FedAvg",
                    self.server_optimizer,
                    K,
                    int(np.sum(observed_mask)),
                    self.num_items,
                )

                return self._global_factors.copy()

            # ------------------------------------------------------------------
            # Phase 3: Community Shrinkage Aggregation (Rounds 6+)
            # ------------------------------------------------------------------
            else:
                self._current_phase = PHASE_SHRINKAGE

                if self._community_map is None or self._centroids is None:
                    logger.warning("Phase 3 reached without Leiden clustering; executing now...")
                    clustering_res = self.leiden_engine.detect_communities(
                        prev_factors,
                        center_for_similarity=True,
                        observed_mask=observed_mask,
                    )
                    self._community_map = clustering_res["community_map"]
                    self._centroids = clustering_res["centroids"]
                    self._num_communities = clustering_res["num_communities"]
                    self._clustering_metadata = clustering_res
                    if round_has_biases:
                        self._bias_centroids = self.leiden_engine.compute_bias_centroids(
                            prev_biases,
                            self._community_map,
                            observed_mask=bias_obs_mask,
                        )
                elif self._should_recluster(r):
                    logger.info(
                        "Dynamic Leiden re-clustering triggered at Round %d [%s res=%.4f]...",
                        r,
                        self.leiden_engine.objective,
                        self.leiden_engine.effective_resolution,
                    )
                    recluster_input = np.where(observed_mask[:, None], opt_factors, prev_raw)
                    clustering_res = self.leiden_engine.detect_communities(
                        recluster_input,
                        center_for_similarity=True,
                        observed_mask=observed_mask,
                    )
                    self._community_map = clustering_res["community_map"]
                    self._centroids = clustering_res["centroids"]
                    self._num_communities = clustering_res["num_communities"]
                    self._clustering_metadata = clustering_res
                    if round_has_biases:
                        recluster_bias_input = np.where(bias_obs_mask, opt_biases, prev_raw_biases)
                        self._bias_centroids = self.leiden_engine.compute_bias_centroids(
                            recluster_bias_input,
                            self._community_map,
                            observed_mask=bias_obs_mask,
                        )
                    logger.info(
                        "Dynamic Re-cluster Round %d Complete: %d communities (Modularity: %.4f, Quality: %.4f)",
                        r,
                        self._num_communities,
                        clustering_res["modularity"],
                        clustering_res["quality"],
                    )

                # Build item centroid matrix from current centroids
                centroid_matrix = np.zeros((self.num_items, self.latent_dim), dtype=np.float32)
                for i in range(self.num_items):
                    comm = self._community_map.get(i, 0)
                    centroid_matrix[i] = self._centroids[comm]

                # Effective shrinkage parameter with decay (equals self.gamma exactly at r=6)
                eff_gamma = self.gamma * (self.gamma_decay ** max(0, r - 6))

                N_i = total_counts[:, None]
                denom = N_i + eff_gamma
                valid_mask = denom > 0.0
                weights_raw = np.zeros_like(N_i)
                weights_centroid = np.zeros_like(N_i)
                weights_raw[valid_mask] = N_i[valid_mask] / denom[valid_mask]
                weights_centroid[valid_mask] = eff_gamma / denom[valid_mask]

                item_raw_vectors = np.where(observed_mask[:, None], opt_factors, centroid_matrix)

                new_factors = weights_raw * item_raw_vectors + weights_centroid * centroid_matrix
                if not np.all(valid_mask):
                    unobserved_global = ~valid_mask.squeeze()
                    new_factors[unobserved_global] = centroid_matrix[unobserved_global]

                self._global_factors = new_factors.astype(np.float32)
                self._raw_factors = item_raw_vectors.astype(np.float32)

                # Dynamic centroid update from uncompounded observed item vectors
                self._centroids = self.leiden_engine.compute_centroids(
                    self._raw_factors,
                    self._community_map,
                    observed_mask=observed_mask,
                )

                if round_has_biases:
                    if self._bias_centroids is None:
                        self._bias_centroids = self.leiden_engine.compute_bias_centroids(
                            opt_biases,
                            self._community_map,
                            observed_mask=bias_obs_mask,
                        )
                    bias_centroid_vec = np.zeros(self.num_items, dtype=np.float32)
                    for i in range(self.num_items):
                        comm = self._community_map.get(i, 0)
                        bias_centroid_vec[i] = float(self._bias_centroids.get(comm, 0.0))

                    eff_bias_gamma = self.bias_gamma * (self.gamma_decay ** max(0, r - 6))
                    denom_b = bias_total_counts + eff_bias_gamma
                    valid_b = denom_b > 0.0
                    w_raw_b = np.zeros_like(bias_total_counts)
                    w_cent_b = np.zeros_like(bias_total_counts)
                    w_raw_b[valid_b] = bias_total_counts[valid_b] / denom_b[valid_b]
                    w_cent_b[valid_b] = eff_bias_gamma / denom_b[valid_b]

                    item_raw_biases = np.where(bias_obs_mask, opt_biases, bias_centroid_vec)
                    new_biases = w_raw_b * item_raw_biases + w_cent_b * bias_centroid_vec
                    if not np.all(valid_b):
                        new_biases[~valid_b] = bias_centroid_vec[~valid_b]

                    self._global_biases = new_biases.astype(np.float32)
                    self._raw_biases = item_raw_biases.astype(np.float32)
                    self._bias_centroids = self.leiden_engine.compute_bias_centroids(
                        self._raw_biases,
                        self._community_map,
                        observed_mask=bias_obs_mask,
                    )

                self._factors_history[r] = self._global_factors.copy()
                self._training_factors_history[r] = self._raw_factors.copy()
                self._biases_history[r] = self._global_biases.copy()
                self._training_biases_history[r] = self._raw_biases.copy()
                self._has_biases_history[r] = round_has_biases
                self._current_round = r

                logger.info(
                    "Aggregated Round %d [Phase 3 Shrinkage/%s eff_gamma=%.2f] across %d clients. Updated %d centroids.",
                    r,
                    self.server_optimizer,
                    eff_gamma,
                    K,
                    len(self._centroids),
                )

                return self._global_factors.copy()

    # --------------------------------------------------------------------------
    # Reset & Testing Helpers
    # --------------------------------------------------------------------------

    def reset(self) -> None:
        """Reset aggregator to initial Round 0 seed state."""
        with self._lock:
            self._global_factors = self._initial_seed_factors.copy()
            self._raw_factors = self._initial_seed_factors.copy()
            self._global_biases = self._initial_seed_biases.copy()
            self._raw_biases = self._initial_seed_biases.copy()
            self._current_round = 0
            self._current_phase = PHASE_WARMUP
            self._server_step = 0
            self._m_factors.fill(0.0)
            self._v_factors.fill(0.0)
            self._m_biases.fill(0.0)
            self._v_biases.fill(0.0)
            self._factors_history = {0: self._initial_seed_factors.copy()}
            self._training_factors_history = {0: self._initial_seed_factors.copy()}
            self._biases_history = {0: self._initial_seed_biases.copy()}
            self._training_biases_history = {0: self._initial_seed_biases.copy()}
            self._has_biases_history = {0: False}
            self._community_map = None
            self._centroids = None
            self._bias_centroids = None
            self._num_communities = None
            self._clustering_metadata = None
            self._item_popularity = np.zeros(self.num_items, dtype=np.float32)
