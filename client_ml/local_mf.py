"""
Local Matrix Factorization (MF) Subsystem for Fed-LCCF Clients.

Implements on-device Matrix Factorization (R ≈ U · V^T [+ B_{u, C(i)}]) with:
- Latent factor dimensionality d=32.
- Vectorized Mini-Batch Stochastic Gradient Descent (SGD) with L2 regularization
  (plus exact pointwise SGD mode when batch_size=1).
- Client-specific adaptive regularization (lambda_k) based on partition density:
    Client 1 (dense 45%): lambda_1 = 0.01
    Client 2 (30%):       lambda_2 = 0.02
    Client 3 (18%):       lambda_3 = 0.05
    Client 4 (sparse 7%): lambda_4 = 0.10
- Strict User Factor Privacy: user factors U and Phase 3 user-community affinities
  B_{u, c} are stored exclusively on-device and NEVER exported or transmitted.
- Phase 1 Unobserved Items Initialization: unobserved items (n_{k,i} == 0)
  are initialized to the mean vector of observed items.
- Phase 3 Leiden Centroid Anchoring & User-Community Personalization:
  * Unobserved items are anchored to their Leiden community centroid mu_{C(i)}.
  * Observed items incur a count-normalized anchoring penalty
    (lambda_anchor / max(n_{k,i}, 1)) * ||v_i - mu_{C(i)}||^2 so rare items borrow
    strength from their community without over-smoothing popular blockbusters.
  * Each user learns a strictly private on-device community preference offset B_{u, C(i)}.
- Optional Local Differential Privacy (L2 norm clipping + calibrated Gaussian noise)
  and Sparse Payload Serialization (transmitting only observed items n_{k,i} > 0).
"""

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

DEFAULT_NUM_USERS = 943
DEFAULT_NUM_ITEMS = 1682
DEFAULT_LATENT_DIM = 32
DEFAULT_LEARNING_RATE = 0.01
DEFAULT_LAMBDA_ANCHOR = 0.02
DEFAULT_BATCH_SIZE = 32
DEFAULT_INIT_SCALE = 0.01
DEFAULT_EPOCHS_PER_ROUND = 5

# Adaptive regularization mapping per client density
ADAPTIVE_LAMBDA_MAP: Dict[int, float] = {
    1: 0.01,  # Client 1: 45% ratings (dense)
    2: 0.02,  # Client 2: 30% ratings
    3: 0.05,  # Client 3: 18% ratings
    4: 0.10,  # Client 4: 7% ratings (sparse, cold-start heavy)
}

# Adaptive regularization for private Phase 3 user-community preference offsets
ADAPTIVE_UC_LAMBDA_MAP: Dict[int, float] = {
    1: 0.20,
    2: 0.25,
    3: 0.35,
    4: 0.50,
}


class MatrixFactorization:
    """
    On-device Matrix Factorization model (R ≈ U · V^T + B_{u, C(i)}).

    Parameters
    ----------
    num_users : int
        Number of users in global catalog (default: 943).
    num_items : int
        Number of items in global catalog (default: 1682).
    latent_dim : int
        Latent embedding dimension d (default: 32).
    learning_rate : float
        SGD learning rate eta (default: 0.01).
    reg_u : Optional[float]
        L2 regularization parameter for user latent factors.
        If None, automatically inferred from client_id adaptive mapping or defaults to 0.02.
    reg_v : Optional[float]
        L2 regularization parameter for item latent factors.
        If None, automatically inferred from client_id adaptive mapping or defaults to 0.02.
    client_id : Optional[int]
        Client identifier (1..4) used for adaptive lambda_k lookup.
    lambda_anchor : float
        Centroid anchoring regularization penalty parameter for Phase 3 (default: 0.02).
    batch_size : int
        Mini-batch size for vectorized SGD updates (default: 32; set 1 for pointwise loop).
    enable_user_community_bias : bool
        Whether to learn private on-device user-community preference offsets B_{u, c}
        during Phase 3 (default: True).
    dp_clip_norm : Optional[float]
        Optional L2 row-norm clipping bound C > 0 for Differential Privacy before upload.
    dp_noise_sigma : float
        Optional Gaussian noise standard deviation sigma >= 0 added to exported item factors
        for Differential Privacy (default: 0.0, disabled).
    random_state : Optional[int]
        Random seed for reproducibility.
    init_scale : float
        Standard deviation for Gaussian initialization N(0, init_scale^2) (default: 0.01).
    use_biases : bool
        Enable Biased MF (mu_k + b_u + b_i + u_u^T v_i + B_{u, C(i)}) (default: False).
    reg_bu : Optional[float]
        L2 regularization parameter for local user biases b_u.
    reg_bi : Optional[float]
        L2 regularization parameter for item biases b_i.
    global_bias : Optional[float]
        Initial local rating offset mu_k (if None and use_biases=True, initialized from training mean in fit()).
    fedprox_mu : float
        Client-side FedProx proximal regularization strength (default: 0.0).
    lr_decay : float
        Per-round exponential learning rate decay factor (default: 1.0).
    dp_bias_clip_norm : Optional[float]
        Optional L1/abs clipping bound for item biases b_i under Differential Privacy.
    dp_count_sigma : float
        Optional Gaussian noise standard deviation (in interaction-count units) added once
        to the uploaded per-item counts n_k (default: 0.0, disabled).
    """

    def __init__(
        self,
        num_users: int = DEFAULT_NUM_USERS,
        num_items: int = DEFAULT_NUM_ITEMS,
        latent_dim: int = DEFAULT_LATENT_DIM,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        reg_u: Optional[float] = None,
        reg_v: Optional[float] = None,
        client_id: Optional[int] = None,
        lambda_anchor: float = DEFAULT_LAMBDA_ANCHOR,
        batch_size: int = DEFAULT_BATCH_SIZE,
        enable_user_community_bias: bool = True,
        dp_clip_norm: Optional[float] = None,
        dp_noise_sigma: float = 0.0,
        random_state: Optional[int] = None,
        init_scale: float = DEFAULT_INIT_SCALE,
        use_biases: bool = False,
        reg_bu: Optional[float] = None,
        reg_bi: Optional[float] = None,
        global_bias: Optional[float] = None,
        fedprox_mu: float = 0.0,
        lr_decay: float = 1.0,
        dp_bias_clip_norm: Optional[float] = None,
        dp_count_sigma: float = 0.0,
    ) -> None:
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.latent_dim = int(latent_dim)
        self.base_learning_rate = float(learning_rate)
        self.learning_rate = float(learning_rate)
        self.lr_decay = float(lr_decay)
        self.client_id = client_id
        self.lambda_anchor = float(lambda_anchor)
        self.batch_size = max(1, int(batch_size))
        self.enable_user_community_bias = bool(enable_user_community_bias)
        self.dp_clip_norm = float(dp_clip_norm) if dp_clip_norm is not None and dp_clip_norm > 0 else None
        self.dp_bias_clip_norm = (
            float(dp_bias_clip_norm) if dp_bias_clip_norm is not None and dp_bias_clip_norm > 0 else None
        )
        self.dp_noise_sigma = max(0.0, float(dp_noise_sigma))
        self.dp_count_sigma = max(0.0, float(dp_count_sigma))
        self.random_state = random_state
        self.init_scale = float(init_scale)
        self.use_biases = bool(use_biases)
        self.fedprox_mu = max(0.0, float(fedprox_mu))

        # Resolve adaptive regularization parameters
        default_reg = 0.02
        if client_id is not None and client_id in ADAPTIVE_LAMBDA_MAP:
            default_reg = ADAPTIVE_LAMBDA_MAP[client_id]

        self.reg_u = float(reg_u) if reg_u is not None else default_reg
        self.reg_v = float(reg_v) if reg_v is not None else default_reg
        self.reg_bu = float(reg_bu) if reg_bu is not None else default_reg
        self.reg_bi = float(reg_bi) if reg_bi is not None else default_reg
        self.reg_uc = ADAPTIVE_UC_LAMBDA_MAP.get(client_id, 0.30) if client_id is not None else 0.30

        self.rng = np.random.default_rng(random_state)

        # Internal private factor matrices and biases
        # U, b_u, mu_k, and B_{u,c} are strictly private: never exported or transmitted.
        self._user_factors: np.ndarray = self.rng.normal(
            loc=0.0,
            scale=self.init_scale,
            size=(self.num_users, self.latent_dim),
        ).astype(np.float32)

        self._global_bias: float = float(global_bias) if global_bias is not None else 0.0
        self._global_bias_initialized: bool = global_bias is not None
        self._user_biases: np.ndarray = np.zeros(self.num_users, dtype=np.float32)

        # V and b_i training buffers (mutated by fit, mean-init, and anchoring)
        self._item_factors: np.ndarray = self.rng.normal(
            loc=0.0,
            scale=self.init_scale,
            size=(self.num_items, self.latent_dim),
        ).astype(np.float32)
        self._item_biases: np.ndarray = np.zeros(self.num_items, dtype=np.float32)

        # Separate inference buffers (never overwritten by anchoring or fit)
        self._global_item_factors: Optional[np.ndarray] = None
        self._global_item_biases: Optional[np.ndarray] = None

        # FedProx round-start reference weights
        self._prox_ref_v: Optional[np.ndarray] = None
        self._prox_ref_b: Optional[np.ndarray] = None
        self._current_round: int = 1

        # Item interaction counts n_{k, i} and precomputed inverse counts 1 / max(n_{k, i}, 1)
        self._interaction_counts: np.ndarray = np.zeros(self.num_items, dtype=np.uint32)
        self._inv_counts: np.ndarray = np.ones(self.num_items, dtype=np.float32)
        self._noisy_counts_cache: Optional[np.ndarray] = None

        # Phase 3 Leiden Community structures & Private User-Community Bias
        self._community_map: Optional[Dict[int, int]] = None
        self._community_centroids: Optional[Dict[int, np.ndarray]] = None
        self._community_bias_centroids: Optional[Dict[int, float]] = None
        self._use_community_anchoring: bool = False
        self._anchoring_targets: np.ndarray = np.zeros((self.num_items, self.latent_dim), dtype=np.float32)
        self._bias_anchoring_targets: np.ndarray = np.zeros(self.num_items, dtype=np.float32)
        self._has_anchor: np.ndarray = np.zeros(self.num_items, dtype=bool)
        self._has_bias_anchor: np.ndarray = np.zeros(self.num_items, dtype=bool)
        self._item_comm_idx: np.ndarray = np.full(self.num_items, -1, dtype=np.int32)
        self._num_communities: int = 0
        # Strictly private user-community affinity matrix B_{u, c} in R^{num_users x num_communities}
        self._user_community_bias: Optional[np.ndarray] = None

        # Training telemetry
        self._num_samples: int = 0
        self._latest_loss: float = 0.0
        self._loss_history: List[float] = []

    # --------------------------------------------------------------------------
    # Dimensions & Properties
    # --------------------------------------------------------------------------

    @property
    def user_factors_shape(self) -> Tuple[int, int]:
        """Return the dimensions of the private user factor matrix U."""
        return self._user_factors.shape

    @property
    def item_factors_shape(self) -> Tuple[int, int]:
        """Return the dimensions of the item factor matrix V."""
        return self._item_factors.shape

    @property
    def latest_train_loss(self) -> float:
        """Return the most recent training MSE loss."""
        return self._latest_loss

    @property
    def global_bias(self) -> float:
        """Return the strictly local client rating offset mu_k."""
        return float(self._global_bias)

    @property
    def loss_history(self) -> List[float]:
        """Return the recorded history of training epoch losses."""
        return list(self._loss_history)

    def set_round(self, round_num: int) -> None:
        """Set the current federated round index (1-based) for LR decay scheduling."""
        self._current_round = max(1, int(round_num))

    def get_user_factors_for_testing(self) -> np.ndarray:
        """
        Return a copy of the private user factors matrix U.

        NOTE: This accessor exists STRICTLY for local white-box unit testing
        and local persistence. It is never invoked by communication handlers
        or export methods.
        """
        return self._user_factors.copy()

    def get_user_biases_for_testing(self) -> np.ndarray:
        """
        Return a copy of the strictly private user biases vector b_u.

        NOTE: Strictly local for white-box evaluation on client test splits; never transmitted.
        """
        return self._user_biases.copy()

    def get_user_community_bias_for_testing(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Return a copy of the private user-community affinity matrix and item-community index map.

        NOTE: Strictly local for white-box evaluation on client test splits; never transmitted.
        """
        if self._user_community_bias is None or not self._use_community_anchoring:
            return None
        return self._user_community_bias.copy(), self._item_comm_idx.copy()

    def get_item_factors(self) -> np.ndarray:
        """Return a copy of the training item factor matrix V."""
        return self._item_factors.copy()

    def set_item_factors(self, item_factors: np.ndarray) -> None:
        """Update the local training item factor matrix V and refresh FedProx V reference."""
        factors = np.asarray(item_factors, dtype=np.float32)
        if factors.shape != (self.num_items, self.latent_dim):
            raise ValueError(
                f"Invalid item factors shape {factors.shape}; expected ({self.num_items}, {self.latent_dim})"
            )
        self._item_factors = factors.copy()
        self._prox_ref_v = self._item_factors.copy()

    def get_item_biases(self) -> np.ndarray:
        """Return a copy of the training item bias vector b_i."""
        return self._item_biases.copy()

    def set_item_biases(self, item_biases: np.ndarray) -> None:
        """Update the local training item bias vector b_i and refresh FedProx bias reference."""
        biases = np.asarray(item_biases, dtype=np.float32)
        if biases.shape != (self.num_items,):
            raise ValueError(f"Invalid item biases shape {biases.shape}; expected ({self.num_items},)")
        self._item_biases = biases.copy()
        self._prox_ref_b = self._item_biases.copy()

    def set_global_factors(
        self,
        item_factors: np.ndarray,
        item_biases: Optional[np.ndarray] = None,
    ) -> None:
        """
        Update the separate inference state (_global_item_factors and optional _global_item_biases).
        This state is never mutated by fit(), initialize_unobserved_items_mean(), or
        anchor_unobserved_items_to_centroids().
        """
        factors = np.asarray(item_factors, dtype=np.float32)
        if factors.shape != (self.num_items, self.latent_dim):
            raise ValueError(
                f"Invalid global item factors shape {factors.shape}; expected ({self.num_items}, {self.latent_dim})"
            )
        self._global_item_factors = factors.copy()
        if item_biases is not None:
            biases = np.asarray(item_biases, dtype=np.float32)
            if biases.shape != (self.num_items,):
                raise ValueError(
                    f"Invalid global item biases shape {biases.shape}; expected ({self.num_items},)"
                )
            self._global_item_biases = biases.copy()

    def get_global_item_factors(self) -> np.ndarray:
        """Return a copy of the inference item factor matrix (falls back to training factors if unset)."""
        if self._global_item_factors is not None:
            return self._global_item_factors.copy()
        return self._item_factors.copy()

    def get_global_item_biases(self) -> np.ndarray:
        """Return a copy of the inference item bias vector (falls back to training biases if unset)."""
        if self._global_item_biases is not None:
            return self._global_item_biases.copy()
        return self._item_biases.copy()

    def set_proximal_reference(
        self,
        v_ref: Optional[np.ndarray],
        b_ref: Optional[np.ndarray] = None,
    ) -> None:
        """Explicitly set FedProx proximal reference weights for the upcoming local training round."""
        if v_ref is not None:
            v_arr = np.asarray(v_ref, dtype=np.float32)
            if v_arr.shape != (self.num_items, self.latent_dim):
                raise ValueError(
                    f"Invalid proximal V reference shape {v_arr.shape}; expected ({self.num_items}, {self.latent_dim})"
                )
            self._prox_ref_v = v_arr.copy()
        if b_ref is not None:
            b_arr = np.asarray(b_ref, dtype=np.float32)
            if b_arr.shape != (self.num_items,):
                raise ValueError(
                    f"Invalid proximal bias reference shape {b_arr.shape}; expected ({self.num_items},)"
                )
            self._prox_ref_b = b_arr.copy()

    def set_interaction_counts(self, counts: np.ndarray) -> None:
        """Set item interaction count vector n_k and update inverse-count weights."""
        c = np.asarray(counts, dtype=np.uint32)
        if c.shape != (self.num_items,):
            raise ValueError(f"Invalid interaction counts shape {c.shape}; expected ({self.num_items},)")
        self._interaction_counts = c.copy()
        self._inv_counts = (1.0 / np.maximum(c.astype(np.float32), 1.0)).astype(np.float32)
        self._noisy_counts_cache = None

    def get_interaction_counts(self) -> np.ndarray:
        """Return a copy of the interaction counts vector n_k."""
        return self._interaction_counts.copy()

    # --------------------------------------------------------------------------
    # Phase 1: Unobserved Item Initialization
    # --------------------------------------------------------------------------

    def initialize_unobserved_items_mean(
        self,
        observed_indices: Optional[Iterable[int]] = None,
        missing_indices: Optional[Iterable[int]] = None,
        interaction_counts: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Initialize unobserved items (n_{k,i} == 0) to the observed items mean vector.

        Formula:
            v_i = (1 / |I_obs|) * sum_{j in I_obs} v_j, for all i in I_unobs.
        """
        if interaction_counts is not None:
            self.set_interaction_counts(interaction_counts)

        if observed_indices is not None and missing_indices is not None:
            obs = np.asarray(list(observed_indices), dtype=np.int32)
            miss = np.asarray(list(missing_indices), dtype=np.int32)
        else:
            obs = np.where(self._interaction_counts > 0)[0]
            miss = np.where(self._interaction_counts == 0)[0]

        if len(obs) == 0:
            mean_vec = np.mean(self._item_factors, axis=0)
        else:
            mean_vec = np.mean(self._item_factors[obs], axis=0)

        if len(miss) > 0:
            self._item_factors[miss] = mean_vec.copy()

        if self.use_biases:
            if len(obs) == 0:
                mean_bias = float(np.mean(self._item_biases))
            else:
                mean_bias = float(np.mean(self._item_biases[obs]))
            if len(miss) > 0:
                self._item_biases[miss] = np.float32(mean_bias)

        return mean_vec

    # --------------------------------------------------------------------------
    # Phase 3: Leiden Community Anchoring & Private User-Community Personalization
    # --------------------------------------------------------------------------

    def set_community_info(
        self,
        community_map: Dict[Union[int, str], int],
        centroids: Dict[Union[int, str], Union[np.ndarray, List[float]]],
        activate_anchoring: bool = True,
        bias_centroids: Optional[Dict[Union[int, str], float]] = None,
    ) -> None:
        """
        Register Leiden community partition and centroids for Phase 3 anchoring
        and initialize/remap private on-device user-community affinities B_{u, c}.
        """
        new_comm_map = {int(k): int(v) for k, v in community_map.items()}
        new_centroids = {
            int(k): np.asarray(v, dtype=np.float32) for k, v in centroids.items()
        }
        new_bias_centroids = (
            {int(k): float(v) for k, v in bias_centroids.items()}
            if bias_centroids is not None
            else None
        )

        # Build contiguous community index mapping (0 .. M-1) for fast array lookup
        sorted_comms = sorted(new_centroids.keys())
        comm_to_dense = {c: idx for idx, c in enumerate(sorted_comms)}
        new_num_comms = len(sorted_comms)

        new_anchoring_targets = np.zeros((self.num_items, self.latent_dim), dtype=np.float32)
        new_bias_anchoring_targets = np.zeros(self.num_items, dtype=np.float32)
        new_has_anchor = np.zeros(self.num_items, dtype=bool)
        new_has_bias_anchor = np.zeros(self.num_items, dtype=bool)
        new_item_comm_idx = np.full(self.num_items, -1, dtype=np.int32)

        for i in range(self.num_items):
            if i in new_comm_map:
                c = new_comm_map[i]
                if c in new_centroids:
                    new_anchoring_targets[i] = new_centroids[c]
                    new_has_anchor[i] = True
                    new_item_comm_idx[i] = comm_to_dense[c]
                if new_bias_centroids is not None and c in new_bias_centroids:
                    new_bias_anchoring_targets[i] = np.float32(new_bias_centroids[c])
                    new_has_bias_anchor[i] = True

        # Preserve/remap B_{u, c} based on community_map equality (never centroids equality)
        if self.enable_user_community_bias and new_num_comms > 0:
            if self._user_community_bias is None:
                self._user_community_bias = np.zeros((self.num_users, new_num_comms), dtype=np.float32)
            elif new_comm_map != self._community_map:
                old_b = self._user_community_bias
                old_idx = self._item_comm_idx
                new_b = np.zeros((self.num_users, new_num_comms), dtype=np.float32)
                for c_new in range(new_num_comms):
                    overlap_mask = (new_item_comm_idx == c_new) & (old_idx >= 0)
                    total = int(np.sum(overlap_mask))
                    if total > 0:
                        old_cols = old_idx[overlap_mask]
                        counts = np.bincount(old_cols, minlength=old_b.shape[1]).astype(np.float32)
                        weights = counts / float(total)
                        new_b[:, c_new] = old_b @ weights
                self._user_community_bias = new_b
            self._num_communities = new_num_comms
        elif new_num_comms == 0:
            self._num_communities = 0

        self._community_map = new_comm_map
        self._community_centroids = new_centroids
        self._community_bias_centroids = new_bias_centroids
        self._use_community_anchoring = activate_anchoring
        self._anchoring_targets = new_anchoring_targets
        self._bias_anchoring_targets = new_bias_anchoring_targets
        self._has_anchor = new_has_anchor
        self._has_bias_anchor = new_has_bias_anchor
        self._item_comm_idx = new_item_comm_idx

    def anchor_unobserved_items_to_centroids(
        self,
        missing_indices: Optional[Iterable[int]] = None,
        interaction_counts: Optional[np.ndarray] = None,
    ) -> int:
        """Anchor unobserved training items (n_{k,i} == 0) to their Leiden community centroid mu_{C(i)}."""
        if interaction_counts is not None:
            self.set_interaction_counts(interaction_counts)

        if missing_indices is not None:
            miss = np.asarray(list(missing_indices), dtype=np.int32)
        else:
            miss = np.where(self._interaction_counts == 0)[0]

        valid_range = miss[(miss >= 0) & (miss < self.num_items)]
        valid_miss = valid_range[self._has_anchor[valid_range]]
        if len(valid_miss) > 0:
            self._item_factors[valid_miss] = self._anchoring_targets[valid_miss]

        if self.use_biases:
            valid_bias_miss = valid_range[self._has_bias_anchor[valid_range]]
            if len(valid_bias_miss) > 0:
                self._item_biases[valid_bias_miss] = self._bias_anchoring_targets[valid_bias_miss]

        return int(len(valid_miss))

    # --------------------------------------------------------------------------
    # Model Training: Vectorized Mini-Batch & Pointwise SGD
    # --------------------------------------------------------------------------

    def fit(
        self,
        users: np.ndarray,
        items: np.ndarray,
        ratings: np.ndarray,
        epochs: int = 5,
        shuffle: bool = True,
        interaction_counts: Optional[np.ndarray] = None,
        round_num: Optional[int] = None,
    ) -> List[float]:
        """
        Train local Matrix Factorization on observed client ratings using vectorized mini-batch SGD.

        Updates:
            e_{ui} = r_{ui} - ([mu_k + b_u + b_i +] u_u * v_i^T [+ B_{u, C(i)}])
            u_u <- u_u + eta * (e_{ui} * v_i - lambda_U * u_u)
            v_i <- v_i + eta * (e_{ui} * u_u - lambda_V * v_i - (lambda_anchor / n_{k,i}) * (v_i - mu_{C(i)}^V) - mu_prox * (v_i - v_{i,ref}))
            b_u <- b_u + eta * (e_{ui} - lambda_bu * b_u)              [when use_biases=True, strictly local]
            b_i <- b_i + eta * (e_{ui} - lambda_bi * b_i - (lambda_anchor / n_{k,i}) * (b_i - mu_{C(i)}^b) - mu_prox * (b_i - b_{i,ref}))
            B_{u, c} <- B_{u, c} + eta_uc * (e_{ui} - lambda_uc * B_{u, c})  [Phase 3, strictly local]
        """
        u_arr = np.asarray(users, dtype=np.int32)
        i_arr = np.asarray(items, dtype=np.int32)
        r_arr = np.asarray(ratings, dtype=np.float32)

        n_samples = len(r_arr)
        if n_samples == 0:
            return []

        self._num_samples = n_samples

        if round_num is not None:
            self._current_round = max(1, int(round_num))

        if self.use_biases and not self._global_bias_initialized:
            self._global_bias = float(np.mean(r_arr))
            self._global_bias_initialized = True

        if interaction_counts is not None:
            self.set_interaction_counts(interaction_counts)
        elif self._interaction_counts.sum() == 0:
            counts = np.zeros(self.num_items, dtype=np.uint32)
            np.add.at(counts, i_arr, 1)
            self.set_interaction_counts(counts)

        # FedProx null-reference guard (snapshot current training weights if fit() is called directly)
        if self.fedprox_mu > 0.0:
            if self._prox_ref_v is None:
                self._prox_ref_v = self._item_factors.copy()
            if self.use_biases and self._prox_ref_b is None:
                self._prox_ref_b = self._item_biases.copy()

        U = self._user_factors
        V = self._item_factors
        use_biases = self.use_biases
        b_u = self._user_biases
        b_i = self._item_biases
        mu_k = np.float32(self._global_bias)
        reg_bu = np.float32(self.reg_bu)
        reg_bi = np.float32(self.reg_bi)

        eff_lr = self.base_learning_rate * (self.lr_decay ** max(0, self._current_round - 1))
        lr = np.float32(eff_lr)
        reg_u = np.float32(self.reg_u)
        reg_v = np.float32(self.reg_v)
        l_anchor = np.float32(self.lambda_anchor)
        use_anchor = self._use_community_anchoring
        has_anchor = self._has_anchor
        anchoring_targets = self._anchoring_targets
        has_bias_anchor = self._has_bias_anchor
        bias_anchoring_targets = self._bias_anchoring_targets
        inv_counts = self._inv_counts
        prox_mu = np.float32(self.fedprox_mu)
        prox_ref_v = self._prox_ref_v
        prox_ref_b = self._prox_ref_b
        item_comm_idx = self._item_comm_idx
        u_comm = self._user_community_bias if (use_anchor and self.enable_user_community_bias) else None
        lr_uc = np.float32(eff_lr * 1.2)
        reg_uc = np.float32(self.reg_uc)
        bsize = self.batch_size

        epoch_losses: List[float] = []

        for _ in range(epochs):
            if shuffle:
                perm = self.rng.permutation(n_samples)
                cur_users = u_arr[perm]
                cur_items = i_arr[perm]
                cur_ratings = r_arr[perm]
            else:
                cur_users = u_arr
                cur_items = i_arr
                cur_ratings = r_arr

            for start in range(0, n_samples, bsize):
                end = min(start + bsize, n_samples)
                ub = cur_users[start:end]
                ib = cur_items[start:end]
                rb = cur_ratings[start:end]

                u_vecs = U[ub]
                v_vecs = V[ib]
                preds = np.sum(u_vecs * v_vecs, axis=1)

                if use_biases:
                    bu_vals = b_u[ub]
                    bi_vals = b_i[ib]
                    preds = preds + mu_k + bu_vals + bi_vals
                else:
                    bu_vals = None
                    bi_vals = None

                if u_comm is not None:
                    cb = item_comm_idx[ib]
                    valid_c = cb >= 0
                    if np.all(valid_c):
                        uc_vals = u_comm[ub, cb]
                        preds = preds + uc_vals
                    elif np.any(valid_c):
                        uc_vals = np.zeros(len(ub), dtype=np.float32)
                        uc_vals[valid_c] = u_comm[ub[valid_c], cb[valid_c]]
                        preds = preds + uc_vals
                    else:
                        uc_vals = None
                else:
                    cb = None
                    valid_c = None
                    uc_vals = None

                err = rb - preds
                grad_u = err[:, None] * v_vecs - reg_u * u_vecs
                grad_v = err[:, None] * u_vecs - reg_v * v_vecs

                if use_biases:
                    grad_bu = err - reg_bu * bu_vals
                    grad_bi = err - reg_bi * bi_vals
                else:
                    grad_bu = None
                    grad_bi = None

                if use_anchor and l_anchor > 0.0:
                    anchor_m = has_anchor[ib]
                    if np.all(anchor_m):
                        w_anchor = (l_anchor * inv_counts[ib])[:, None]
                        grad_v = grad_v - w_anchor * (v_vecs - anchoring_targets[ib])
                    elif np.any(anchor_m):
                        ib_a = ib[anchor_m]
                        w_anchor = (l_anchor * inv_counts[ib_a])[:, None]
                        grad_v[anchor_m] -= w_anchor * (v_vecs[anchor_m] - anchoring_targets[ib_a])

                    if use_biases and grad_bi is not None:
                        b_anchor_m = has_bias_anchor[ib]
                        if np.all(b_anchor_m):
                            w_anchor_b = l_anchor * inv_counts[ib]
                            grad_bi = grad_bi - w_anchor_b * (bi_vals - bias_anchoring_targets[ib])
                        elif np.any(b_anchor_m):
                            ib_ba = ib[b_anchor_m]
                            w_anchor_b = l_anchor * inv_counts[ib_ba]
                            grad_bi[b_anchor_m] -= w_anchor_b * (bi_vals[b_anchor_m] - bias_anchoring_targets[ib_ba])

                if prox_mu > 0.0 and prox_ref_v is not None:
                    grad_v = grad_v - prox_mu * (v_vecs - prox_ref_v[ib])
                    if use_biases and grad_bi is not None and prox_ref_b is not None:
                        grad_bi = grad_bi - prox_mu * (bi_vals - prox_ref_b[ib])

                np.add.at(U, ub, lr * grad_u)
                np.add.at(V, ib, lr * grad_v)

                if use_biases and grad_bu is not None and grad_bi is not None:
                    np.add.at(b_u, ub, lr * grad_bu)
                    np.add.at(b_i, ib, lr * grad_bi)

                if u_comm is not None and uc_vals is not None:
                    if np.all(valid_c):
                        np.add.at(u_comm, (ub, cb), lr_uc * (err - reg_uc * uc_vals))
                    elif np.any(valid_c):
                        np.add.at(
                            u_comm,
                            (ub[valid_c], cb[valid_c]),
                            lr_uc * (err[valid_c] - reg_uc * uc_vals[valid_c]),
                        )

            if use_anchor:
                self.anchor_unobserved_items_to_centroids()

            # Post-epoch MSE loss computation (vectorized, uses training state)
            epoch_preds = self._raw_predict_batch(u_arr, i_arr)
            epoch_loss = float(np.mean((r_arr - epoch_preds) ** 2))
            epoch_losses.append(epoch_loss)

        self._latest_loss = epoch_losses[-1] if epoch_losses else 0.0
        self._loss_history.extend(epoch_losses)

        return epoch_losses

    # --------------------------------------------------------------------------
    # Prediction & Evaluation
    # --------------------------------------------------------------------------

    def _resolve_item_matrices(
        self,
        external_item_factors: Optional[np.ndarray] = None,
        external_item_biases: Optional[np.ndarray] = None,
        use_global: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Resolve active item factors V and biases b_i for prediction."""
        if external_item_factors is not None:
            v_mat = external_item_factors
        elif use_global and self._global_item_factors is not None:
            v_mat = self._global_item_factors
        else:
            v_mat = self._item_factors

        if external_item_biases is not None:
            b_mat = external_item_biases
        elif use_global and self._global_item_biases is not None:
            b_mat = self._global_item_biases
        else:
            b_mat = self._item_biases

        return v_mat, b_mat

    def _raw_predict_batch(
        self,
        u_arr: np.ndarray,
        i_arr: np.ndarray,
        external_item_factors: Optional[np.ndarray] = None,
        external_item_biases: Optional[np.ndarray] = None,
        use_global: bool = False,
    ) -> np.ndarray:
        """Compute unclipped predictions including biases and private Phase 3 user-community affinities."""
        V_mat, B_mat = self._resolve_item_matrices(
            external_item_factors=external_item_factors,
            external_item_biases=external_item_biases,
            use_global=use_global,
        )
        preds = np.sum(self._user_factors[u_arr] * V_mat[i_arr], axis=1)
        if self.use_biases:
            preds = preds + np.float32(self._global_bias) + self._user_biases[u_arr] + B_mat[i_arr]
        if self._use_community_anchoring and self._user_community_bias is not None:
            cb = self._item_comm_idx[i_arr]
            valid_c = cb >= 0
            if np.all(valid_c):
                preds = preds + self._user_community_bias[u_arr, cb]
            elif np.any(valid_c):
                preds[valid_c] += self._user_community_bias[u_arr[valid_c], cb[valid_c]]
        return preds

    def predict(
        self,
        user_id: int,
        item_id: int,
        clip_range: Optional[Tuple[float, float]] = (1.0, 5.0),
        use_global: bool = False,
    ) -> float:
        """Predict rating for a single user-item pair."""
        V_mat, B_mat = self._resolve_item_matrices(use_global=use_global)
        dot = float(np.dot(self._user_factors[user_id], V_mat[item_id]))
        if self.use_biases:
            dot += float(self._global_bias) + float(self._user_biases[user_id]) + float(B_mat[item_id])
        if self._use_community_anchoring and self._user_community_bias is not None:
            c_idx = int(self._item_comm_idx[item_id])
            if c_idx >= 0:
                dot += float(self._user_community_bias[user_id, c_idx])
        if clip_range is not None:
            dot = max(clip_range[0], min(clip_range[1], dot))
        return dot

    def predict_batch(
        self,
        users: np.ndarray,
        items: np.ndarray,
        clip_range: Optional[Tuple[float, float]] = (1.0, 5.0),
        external_item_factors: Optional[np.ndarray] = None,
        external_item_biases: Optional[np.ndarray] = None,
        use_global: bool = False,
        fallback_mean: Optional[float] = None,
    ) -> np.ndarray:
        """Vectorized prediction for arrays of user and item indices."""
        u_arr = np.asarray(users, dtype=np.int32)
        i_arr = np.asarray(items, dtype=np.int32)
        V_mat, _ = self._resolve_item_matrices(
            external_item_factors=external_item_factors,
            external_item_biases=external_item_biases,
            use_global=use_global,
        )
        preds = self._raw_predict_batch(
            u_arr,
            i_arr,
            external_item_factors=external_item_factors,
            external_item_biases=external_item_biases,
            use_global=use_global,
        )
        if fallback_mean is not None and len(i_arr) > 0:
            item_norms = np.linalg.norm(V_mat[i_arr], axis=1)
            uninit_mask = item_norms < 1e-5
            if np.any(uninit_mask):
                preds = preds.copy()
                preds[uninit_mask] = np.float32(fallback_mean)
        if clip_range is not None:
            np.clip(preds, clip_range[0], clip_range[1], out=preds)
        return preds

    def evaluate_rmse(
        self,
        users: np.ndarray,
        items: np.ndarray,
        ratings: np.ndarray,
        clip_range: Optional[Tuple[float, float]] = (1.0, 5.0),
        use_global: bool = False,
        fallback_mean: Optional[float] = None,
    ) -> float:
        """Calculate Root Mean Squared Error (RMSE)."""
        preds = self.predict_batch(
            users,
            items,
            clip_range=clip_range,
            use_global=use_global,
            fallback_mean=fallback_mean,
        )
        r_arr = np.asarray(ratings, dtype=np.float32)
        return float(np.sqrt(np.mean((r_arr - preds) ** 2)))

    def evaluate_mae(
        self,
        users: np.ndarray,
        items: np.ndarray,
        ratings: np.ndarray,
        clip_range: Optional[Tuple[float, float]] = (1.0, 5.0),
        use_global: bool = False,
        fallback_mean: Optional[float] = None,
    ) -> float:
        """Calculate Mean Absolute Error (MAE)."""
        preds = self.predict_batch(
            users,
            items,
            clip_range=clip_range,
            use_global=use_global,
            fallback_mean=fallback_mean,
        )
        r_arr = np.asarray(ratings, dtype=np.float32)
        return float(np.mean(np.abs(r_arr - preds)))

    def compute_loss(
        self,
        users: np.ndarray,
        items: np.ndarray,
        ratings: np.ndarray,
    ) -> float:
        """Calculate unclipped Mean Squared Error (MSE) loss."""
        preds = self.predict_batch(users, items, clip_range=None)
        r_arr = np.asarray(ratings, dtype=np.float32)
        return float(np.mean((r_arr - preds) ** 2))

    # --------------------------------------------------------------------------
    # Privacy Enforcement, Differential Privacy & Federated Upload Payload
    # --------------------------------------------------------------------------

    def _export_sanitized_item_factors(self) -> np.ndarray:
        """
        Return a defensive copy of item factors V_k with optional L2 norm clipping
        and calibrated Gaussian Differential Privacy noise applied to all rows.
        """
        v_export = self._item_factors.copy()

        if self.dp_clip_norm is not None:
            norms = np.linalg.norm(v_export, axis=1, keepdims=True)
            scale = np.minimum(1.0, self.dp_clip_norm / np.maximum(norms, 1e-9))
            v_export = (v_export * scale).astype(np.float32)

        if self.dp_noise_sigma > 0.0:
            # Perturb every row so unrated items are indistinguishable from rated ones
            v_export += self.rng.normal(
                loc=0.0,
                scale=self.dp_noise_sigma,
                size=v_export.shape,
            ).astype(np.float32)

        return v_export

    def _export_sanitized_item_biases(self) -> np.ndarray:
        """
        Return a defensive copy of item biases b_i with optional magnitude clipping
        and calibrated Gaussian Differential Privacy noise applied to all items.
        """
        b_export = self._item_biases.copy()
        clip_bound = self.dp_bias_clip_norm if self.dp_bias_clip_norm is not None else self.dp_clip_norm
        if clip_bound is not None:
            b_export = np.clip(b_export, -clip_bound, clip_bound).astype(np.float32)

        if self.dp_noise_sigma > 0.0:
            b_export += self.rng.normal(
                loc=0.0,
                scale=self.dp_noise_sigma,
                size=b_export.shape,
            ).astype(np.float32)

        return b_export

    def _export_item_counts(self) -> np.ndarray:
        """
        Return item interaction counts n_k to upload, optionally protected with
        Gaussian noise (dp_count_sigma) drawn once and cached to prevent multi-round averaging.
        """
        if self.dp_count_sigma <= 0.0:
            return self._interaction_counts.copy()
        if self._noisy_counts_cache is None:
            noisy = self._interaction_counts.astype(np.float64) + self.rng.normal(
                0.0, self.dp_count_sigma, size=self.num_items
            )
            self._noisy_counts_cache = np.clip(np.rint(noisy), 0, None).astype(np.uint32)
        return self._noisy_counts_cache.copy()

    def get_upload_payload(self) -> Tuple[np.ndarray, np.ndarray, int, float]:
        """
        Extract the privacy-preserving client upload payload.

        PRIVACY GUARANTEE:
        Private user factors U, user biases b_u, local offset mu_k, and user-community
        affinities B_{u, c} are strictly excluded from this payload.
        """
        return (
            self._export_sanitized_item_factors(),
            self._export_item_counts(),
            int(self._num_samples),
            float(self._latest_loss),
        )

    def get_upload_payload_dict(
        self,
        round_num: int,
        client_id: Optional[int] = None,
        sparse: bool = False,
        include_legacy_aliases: bool = False,
        include_biases: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Construct the serialized JSON payload for HTTP POST /api/v1/fl/upload_factors.

        Parameters
        ----------
        round_num : int
            Current communication round number.
        client_id : Optional[int]
            Client identifier (defaults to self.client_id or 1).
        sparse : bool
            If True, transmits only observed item rows (n_{k,i} > 0) to minimize
            network bandwidth on sparse/cold-start clients (default: False).
        include_legacy_aliases : bool
            If True, duplicates 'factors' and 'counts' keys (default: False to halve JSON size).
        include_biases : Optional[bool]
            Whether to include item biases in the payload (defaults to self.use_biases).
        """
        cid = client_id if client_id is not None else (self.client_id if self.client_id is not None else 1)
        v_export = self._export_sanitized_item_factors()
        counts_export = self._export_item_counts()
        send_biases = self.use_biases if include_biases is None else bool(include_biases)
        b_export = self._export_sanitized_item_biases() if send_biases else None

        if sparse:
            obs_idx = np.where(self._interaction_counts > 0)[0]
            payload: Dict[str, Any] = {
                "client_id": int(cid),
                "round": int(round_num),
                "is_sparse": True,
                "num_items": int(self.num_items),
                "observed_indices": obs_idx.astype(int).tolist(),
                "sparse_item_factors": v_export[obs_idx].tolist(),
                "sparse_item_counts": [int(c) for c in counts_export[obs_idx].tolist()],
                "num_samples": int(self._num_samples),
                "local_loss": float(self._latest_loss),
            }
            if b_export is not None:
                payload["sparse_item_biases"] = [float(x) for x in b_export[obs_idx].tolist()]
        else:
            v_list = v_export.tolist()
            n_list = [int(c) for c in counts_export.tolist()]
            payload = {
                "client_id": int(cid),
                "round": int(round_num),
                "item_factors": v_list,
                "item_counts": n_list,
                "num_samples": int(self._num_samples),
                "local_loss": float(self._latest_loss),
            }
            if b_export is not None:
                payload["item_biases"] = [float(x) for x in b_export.tolist()]
            if include_legacy_aliases:
                payload["factors"] = v_list
                payload["counts"] = n_list

        # Assert strict privacy invariants
        for forbidden_key in (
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
        ):
            assert forbidden_key not in payload

        return payload

    # --------------------------------------------------------------------------
    # Local Persistence (Client-Side Storage)
    # --------------------------------------------------------------------------

    def save_user_factors(self, filepath: Union[str, Path]) -> None:
        """Save private user factors U to local client disk storage."""
        path = Path(filepath).resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(path), self._user_factors)

    def load_user_factors(self, filepath: Union[str, Path]) -> None:
        """Load private user factors U from local client disk storage."""
        path = Path(filepath).resolve()
        if not path.exists():
            raise FileNotFoundError(f"User factors file not found: {path}")
        loaded = np.load(str(path))
        if loaded.shape != (self.num_users, self.latent_dim):
            raise ValueError(
                f"Invalid user factors shape {loaded.shape}; expected ({self.num_users}, {self.latent_dim})"
            )
        self._user_factors = loaded.astype(np.float32).copy()

    def __repr__(self) -> str:
        return (
            f"MatrixFactorization(users={self.num_users}, items={self.num_items}, "
            f"d={self.latent_dim}, client_id={self.client_id}, reg_u={self.reg_u}, "
            f"reg_v={self.reg_v}, anchored={self._use_community_anchoring}, "
            f"dp_sigma={self.dp_noise_sigma})"
        )
