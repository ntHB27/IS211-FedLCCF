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
        init_scale: float = 0.01,
    ) -> None:
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.latent_dim = int(latent_dim)
        self.learning_rate = float(learning_rate)
        self.client_id = client_id
        self.lambda_anchor = float(lambda_anchor)
        self.batch_size = max(1, int(batch_size))
        self.enable_user_community_bias = bool(enable_user_community_bias)
        self.dp_clip_norm = float(dp_clip_norm) if dp_clip_norm is not None and dp_clip_norm > 0 else None
        self.dp_noise_sigma = max(0.0, float(dp_noise_sigma))
        self.random_state = random_state
        self.init_scale = float(init_scale)

        # Resolve adaptive regularization parameters
        default_reg = 0.02
        if client_id is not None and client_id in ADAPTIVE_LAMBDA_MAP:
            default_reg = ADAPTIVE_LAMBDA_MAP[client_id]

        self.reg_u = float(reg_u) if reg_u is not None else default_reg
        self.reg_v = float(reg_v) if reg_v is not None else default_reg
        self.reg_uc = ADAPTIVE_UC_LAMBDA_MAP.get(client_id, 0.30) if client_id is not None else 0.30

        self.rng = np.random.default_rng(random_state)

        # Internal private factor matrices
        # U is strictly private: never exported, serialized in upload payload, or transmitted.
        self._user_factors: np.ndarray = self.rng.normal(
            loc=0.0,
            scale=self.init_scale,
            size=(self.num_users, self.latent_dim),
        ).astype(np.float32)

        # V is public to the federated aggregation protocol
        self._item_factors: np.ndarray = self.rng.normal(
            loc=0.0,
            scale=self.init_scale,
            size=(self.num_items, self.latent_dim),
        ).astype(np.float32)

        # Item interaction counts n_{k, i} and precomputed inverse counts 1 / max(n_{k, i}, 1)
        self._interaction_counts: np.ndarray = np.zeros(self.num_items, dtype=np.uint32)
        self._inv_counts: np.ndarray = np.ones(self.num_items, dtype=np.float32)

        # Phase 3 Leiden Community structures & Private User-Community Bias
        self._community_map: Optional[Dict[int, int]] = None
        self._community_centroids: Optional[Dict[int, np.ndarray]] = None
        self._use_community_anchoring: bool = False
        self._anchoring_targets: np.ndarray = np.zeros((self.num_items, self.latent_dim), dtype=np.float32)
        self._has_anchor: np.ndarray = np.zeros(self.num_items, dtype=bool)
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
    def loss_history(self) -> List[float]:
        """Return the recorded history of training epoch losses."""
        return list(self._loss_history)

    def get_user_factors_for_testing(self) -> np.ndarray:
        """
        Return a copy of the private user factors matrix U.

        NOTE: This accessor exists STRICTLY for local white-box unit testing
        and local persistence. It is never invoked by communication handlers
        or export methods.
        """
        return self._user_factors.copy()

    def get_user_community_bias_for_testing(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """
        Return a copy of the private user-community affinity matrix and item-community index map.

        NOTE: Strictly local for white-box evaluation on client test splits; never transmitted.
        """
        if self._user_community_bias is None or not self._use_community_anchoring:
            return None
        return self._user_community_bias.copy(), self._item_comm_idx.copy()

    def get_item_factors(self) -> np.ndarray:
        """Return a copy of the item factor matrix V."""
        return self._item_factors.copy()

    def set_item_factors(self, item_factors: np.ndarray) -> None:
        """Update the local item factor matrix V with global aggregated factors."""
        factors = np.asarray(item_factors, dtype=np.float32)
        if factors.shape != (self.num_items, self.latent_dim):
            raise ValueError(
                f"Invalid item factors shape {factors.shape}; expected ({self.num_items}, {self.latent_dim})"
            )
        self._item_factors = factors.copy()

    def set_interaction_counts(self, counts: np.ndarray) -> None:
        """Set item interaction count vector n_k and update inverse-count weights."""
        c = np.asarray(counts, dtype=np.uint32)
        if c.shape != (self.num_items,):
            raise ValueError(f"Invalid interaction counts shape {c.shape}; expected ({self.num_items},)")
        self._interaction_counts = c.copy()
        self._inv_counts = (1.0 / np.maximum(c.astype(np.float32), 1.0)).astype(np.float32)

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

        return mean_vec

    # --------------------------------------------------------------------------
    # Phase 3: Leiden Community Anchoring & Private User-Community Personalization
    # --------------------------------------------------------------------------

    def set_community_info(
        self,
        community_map: Dict[Union[int, str], int],
        centroids: Dict[Union[int, str], Union[np.ndarray, List[float]]],
        activate_anchoring: bool = True,
    ) -> None:
        """
        Register Leiden community partition and centroids for Phase 3 anchoring
        and initialize/preserve private on-device user-community affinities.
        """
        self._community_map = {int(k): int(v) for k, v in community_map.items()}
        self._community_centroids = {
            int(k): np.asarray(v, dtype=np.float32) for k, v in centroids.items()
        }
        self._use_community_anchoring = activate_anchoring

        # Build contiguous community index mapping (0 .. M-1) for fast array lookup
        sorted_comms = sorted(self._community_centroids.keys())
        comm_to_dense = {c: idx for idx, c in enumerate(sorted_comms)}
        num_comms = len(sorted_comms)

        self._anchoring_targets.fill(0.0)
        self._has_anchor.fill(False)
        self._item_comm_idx.fill(-1)

        for i in range(self.num_items):
            if i in self._community_map:
                c = self._community_map[i]
                if c in self._community_centroids:
                    self._anchoring_targets[i] = self._community_centroids[c]
                    self._has_anchor[i] = True
                    self._item_comm_idx[i] = comm_to_dense[c]

        if self.enable_user_community_bias and num_comms > 0:
            if self._user_community_bias is None or self._num_communities != num_comms:
                self._user_community_bias = np.zeros((self.num_users, num_comms), dtype=np.float32)
            self._num_communities = num_comms

    def anchor_unobserved_items_to_centroids(
        self,
        missing_indices: Optional[Iterable[int]] = None,
        interaction_counts: Optional[np.ndarray] = None,
    ) -> int:
        """Anchor unobserved items (n_{k,i} == 0) to their Leiden community centroid mu_{C(i)}."""
        if interaction_counts is not None:
            self.set_interaction_counts(interaction_counts)

        if missing_indices is not None:
            miss = np.asarray(list(missing_indices), dtype=np.int32)
        else:
            miss = np.where(self._interaction_counts == 0)[0]

        valid_miss = miss[(miss >= 0) & (miss < self.num_items)]
        valid_miss = valid_miss[self._has_anchor[valid_miss]]
        if len(valid_miss) > 0:
            self._item_factors[valid_miss] = self._anchoring_targets[valid_miss]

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
    ) -> List[float]:
        """
        Train local Matrix Factorization on observed client ratings using vectorized mini-batch SGD.

        Updates:
            e_{ui} = r_{ui} - (u_u * v_i^T + B_{u, C(i)})
            u_u <- u_u + eta * (e_{ui} * v_i - lambda_U * u_u)
            v_i <- v_i + eta * (e_{ui} * u_u - lambda_V * v_i - (lambda_anchor / n_{k,i}) * (v_i - mu_{C(i)}))
            B_{u, c} <- B_{u, c} + eta_uc * (e_{ui} - lambda_uc * B_{u, c})  [Phase 3, strictly local]
        """
        u_arr = np.asarray(users, dtype=np.int32)
        i_arr = np.asarray(items, dtype=np.int32)
        r_arr = np.asarray(ratings, dtype=np.float32)

        n_samples = len(r_arr)
        if n_samples == 0:
            return []

        self._num_samples = n_samples

        if interaction_counts is not None:
            self.set_interaction_counts(interaction_counts)
        elif self._interaction_counts.sum() == 0:
            counts = np.zeros(self.num_items, dtype=np.uint32)
            np.add.at(counts, i_arr, 1)
            self.set_interaction_counts(counts)

        U = self._user_factors
        V = self._item_factors
        lr = np.float32(self.learning_rate)
        reg_u = np.float32(self.reg_u)
        reg_v = np.float32(self.reg_v)
        l_anchor = np.float32(self.lambda_anchor)
        use_anchor = self._use_community_anchoring
        has_anchor = self._has_anchor
        anchoring_targets = self._anchoring_targets
        inv_counts = self._inv_counts
        item_comm_idx = self._item_comm_idx
        u_comm = self._user_community_bias if (use_anchor and self.enable_user_community_bias) else None
        lr_uc = np.float32(self.learning_rate * 1.2)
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

                if use_anchor and l_anchor > 0.0:
                    anchor_m = has_anchor[ib]
                    if np.all(anchor_m):
                        w_anchor = (l_anchor * inv_counts[ib])[:, None]
                        grad_v = grad_v - w_anchor * (v_vecs - anchoring_targets[ib])
                    elif np.any(anchor_m):
                        ib_a = ib[anchor_m]
                        w_anchor = (l_anchor * inv_counts[ib_a])[:, None]
                        grad_v[anchor_m] -= w_anchor * (v_vecs[anchor_m] - anchoring_targets[ib_a])

                np.add.at(U, ub, lr * grad_u)
                np.add.at(V, ib, lr * grad_v)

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

            # Post-epoch MSE loss computation (vectorized)
            epoch_preds = self._raw_predict_batch(u_arr, i_arr)
            epoch_loss = float(np.mean((r_arr - epoch_preds) ** 2))
            epoch_losses.append(epoch_loss)

        self._latest_loss = epoch_losses[-1] if epoch_losses else 0.0
        self._loss_history.extend(epoch_losses)

        return epoch_losses

    # --------------------------------------------------------------------------
    # Prediction & Evaluation
    # --------------------------------------------------------------------------

    def _raw_predict_batch(
        self,
        u_arr: np.ndarray,
        i_arr: np.ndarray,
        external_item_factors: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute unclipped predictions including private Phase 3 user-community affinities."""
        V_mat = external_item_factors if external_item_factors is not None else self._item_factors
        preds = np.sum(self._user_factors[u_arr] * V_mat[i_arr], axis=1)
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
    ) -> float:
        """Predict rating for a single user-item pair."""
        dot = float(np.dot(self._user_factors[user_id], self._item_factors[item_id]))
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
    ) -> np.ndarray:
        """Vectorized prediction for arrays of user and item indices."""
        u_arr = np.asarray(users, dtype=np.int32)
        i_arr = np.asarray(items, dtype=np.int32)
        preds = self._raw_predict_batch(u_arr, i_arr, external_item_factors=external_item_factors)
        if clip_range is not None:
            np.clip(preds, clip_range[0], clip_range[1], out=preds)
        return preds

    def evaluate_rmse(
        self,
        users: np.ndarray,
        items: np.ndarray,
        ratings: np.ndarray,
        clip_range: Optional[Tuple[float, float]] = (1.0, 5.0),
    ) -> float:
        """Calculate Root Mean Squared Error (RMSE)."""
        preds = self.predict_batch(users, items, clip_range=clip_range)
        r_arr = np.asarray(ratings, dtype=np.float32)
        return float(np.sqrt(np.mean((r_arr - preds) ** 2)))

    def evaluate_mae(
        self,
        users: np.ndarray,
        items: np.ndarray,
        ratings: np.ndarray,
        clip_range: Optional[Tuple[float, float]] = (1.0, 5.0),
    ) -> float:
        """Calculate Mean Absolute Error (MAE)."""
        preds = self.predict_batch(users, items, clip_range=clip_range)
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
        and calibrated Gaussian Differential Privacy noise applied to observed rows.
        """
        v_export = self._item_factors.copy()

        if self.dp_clip_norm is not None:
            norms = np.linalg.norm(v_export, axis=1, keepdims=True)
            scale = np.minimum(1.0, self.dp_clip_norm / np.maximum(norms, 1e-9))
            v_export = (v_export * scale).astype(np.float32)

        if self.dp_noise_sigma > 0.0:
            obs_mask = self._interaction_counts > 0
            if np.any(obs_mask):
                noise = self.rng.normal(
                    loc=0.0,
                    scale=self.dp_noise_sigma,
                    size=(int(np.sum(obs_mask)), self.latent_dim),
                ).astype(np.float32)
                v_export[obs_mask] += noise
            else:
                v_export += self.rng.normal(
                    loc=0.0,
                    scale=self.dp_noise_sigma,
                    size=v_export.shape,
                ).astype(np.float32)

        return v_export

    def get_upload_payload(self) -> Tuple[np.ndarray, np.ndarray, int, float]:
        """
        Extract the privacy-preserving client upload payload.

        PRIVACY GUARANTEE:
        Private user factors U and user-community affinities B_{u, c} are strictly
        excluded from this payload.
        """
        return (
            self._export_sanitized_item_factors(),
            self._interaction_counts.copy(),
            int(self._num_samples),
            float(self._latest_loss),
        )

    def get_upload_payload_dict(
        self,
        round_num: int,
        client_id: Optional[int] = None,
        sparse: bool = False,
        include_legacy_aliases: bool = False,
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
        """
        cid = client_id if client_id is not None else (self.client_id if self.client_id is not None else 1)
        v_export = self._export_sanitized_item_factors()

        if sparse:
            obs_idx = np.where(self._interaction_counts > 0)[0]
            payload: Dict[str, Any] = {
                "client_id": int(cid),
                "round": int(round_num),
                "is_sparse": True,
                "num_items": int(self.num_items),
                "observed_indices": obs_idx.astype(int).tolist(),
                "sparse_item_factors": v_export[obs_idx].tolist(),
                "sparse_item_counts": [int(c) for c in self._interaction_counts[obs_idx].tolist()],
                "num_samples": int(self._num_samples),
                "local_loss": float(self._latest_loss),
            }
        else:
            v_list = v_export.tolist()
            n_list = [int(c) for c in self._interaction_counts.tolist()]
            payload = {
                "client_id": int(cid),
                "round": int(round_num),
                "item_factors": v_list,
                "item_counts": n_list,
                "num_samples": int(self._num_samples),
                "local_loss": float(self._latest_loss),
            }
            if include_legacy_aliases:
                payload["factors"] = v_list
                payload["counts"] = n_list

        # Assert strict privacy invariants
        for forbidden_key in (
            "user_factors",
            "_user_factors",
            "U",
            "user_community_bias",
            "_user_community_bias",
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
