"""
Centralized Baseline Implementations for Fed-LCCF Comparative Evaluation.

Implements two single-machine rating-only baselines on the unified 80k/20k MovieLens 100K split:
1. CentralizedLCCFBaseline:
   Faithful reproduction of Tokala et al., Scientific Reports (2026)
   "Leveraging Leiden communities for enhanced collaborative filtering with matrix factorization techniques":
   - Weighted bipartite graph BG = (V1 U V2, E) with edge weight = rating r_{ui}.
   - Leiden community detection with CPMVertexPartition (n_iterations=100, tuned resolution).
   - Independent Pure Matrix Factorization (r_hat = u_u^T v_i, alpha=0.005, beta=0.02) per community submatrix.
   - Rating-only Global Pure MF fallback for cross-community test edges and tiny communities.

2. CentralizedBiasedMFBaseline:
   Single-machine Biased Matrix Factorization (r_hat = mu + b_u + b_i + u_u^T v_i)
   trained on all 80,000 training ratings with SGD, L2 regularization, and LR decay.

Strict Privacy / Rating-Only Invariant:
- Uses ONLY (user_id, item_id, rating) tuples from client training SQLite DBs.
- NEVER reads item_mapping.json, genres, titles, or external side-features.
"""

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import igraph as ig
import leidenalg
import numpy as np

from fedlccf_prototype.client_ml.local_mf import (
    DEFAULT_INIT_SCALE,
    DEFAULT_LATENT_DIM,
    DEFAULT_NUM_ITEMS,
    DEFAULT_NUM_USERS,
    MatrixFactorization,
)
from fedlccf_prototype.data.client_data_loader import ClientDataLoader
from fedlccf_prototype.orchestrator.evaluator import Evaluator


def load_centralized_train_samples(
    data_dir: Union[str, Path],
    num_clients: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and concatenate all client training ratings (80,000 ratings) strictly rating-only."""
    d_path = Path(data_dir).resolve()
    u_parts: List[np.ndarray] = []
    i_parts: List[np.ndarray] = []
    r_parts: List[np.ndarray] = []
    for cid in range(1, num_clients + 1):
        db_p = d_path / f"client_{cid}.db"
        if not db_p.exists():
            raise FileNotFoundError(f"Missing client database: {db_p}")
        loader = ClientDataLoader(db_p)
        u, i, r = loader.get_train_samples()
        u_parts.append(u)
        i_parts.append(i)
        r_parts.append(r)

    return (
        np.concatenate(u_parts).astype(np.int32),
        np.concatenate(i_parts).astype(np.int32),
        np.concatenate(r_parts).astype(np.float32),
    )


class CentralizedLCCFBaseline:
    """
    Centralized Leiden Community Collaborative Filtering (Base Paper: Tokala et al., 2026).
    """

    def __init__(
        self,
        num_users: int = DEFAULT_NUM_USERS,
        num_items: int = DEFAULT_NUM_ITEMS,
        latent_dim: int = DEFAULT_LATENT_DIM,
        learning_rate: float = 0.005,
        reg: float = 0.02,
        epochs: int = 40,
        batch_size: int = 64,
        cpm_resolution: float = 0.10,
        leiden_iterations: int = 100,
        min_community_ratings: int = 20,
        init_scale: float = DEFAULT_INIT_SCALE,
        seed: int = 42,
    ) -> None:
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.latent_dim = int(latent_dim)
        self.learning_rate = float(learning_rate)
        self.reg = float(reg)
        self.epochs = int(epochs)
        self.batch_size = max(1, int(batch_size))
        self.cpm_resolution = float(cpm_resolution)
        self.leiden_iterations = int(leiden_iterations)
        self.min_community_ratings = int(min_community_ratings)
        self.init_scale = float(init_scale)
        self.seed = int(seed)

        self.user_comm: Optional[np.ndarray] = None
        self.item_comm: Optional[np.ndarray] = None
        self.num_communities: int = 0
        self.clustering_quality: float = 0.0
        self.intra_community_ratio: float = 0.0
        self.community_models: Dict[int, Tuple[Dict[int, int], Dict[int, int], MatrixFactorization]] = {}
        self.global_model: Optional[MatrixFactorization] = None
        self.train_mean: float = 3.5

    def _detect_bipartite_communities(
        self,
        users: np.ndarray,
        items: np.ndarray,
        ratings: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build weighted bipartite graph and run Leiden CPMVertexPartition."""
        total_nodes = self.num_users + self.num_items
        edges = list(zip(users.tolist(), (items + self.num_users).tolist()))
        weights = ratings.astype(float).tolist()

        graph = ig.Graph(n=total_nodes, edges=edges, directed=False)
        graph.es["weight"] = weights

        partition = leidenalg.find_partition(
            graph,
            leidenalg.CPMVertexPartition,
            weights="weight",
            resolution_parameter=self.cpm_resolution,
            n_iterations=self.leiden_iterations,
            seed=self.seed,
        )

        membership = np.asarray(partition.membership, dtype=np.int32)
        self.user_comm = membership[: self.num_users]
        self.item_comm = membership[self.num_users :]
        self.num_communities = int(len(np.unique(membership)))
        self.clustering_quality = float(partition.quality())
        return self.user_comm, self.item_comm

    def fit(
        self,
        users: np.ndarray,
        items: np.ndarray,
        ratings: np.ndarray,
    ) -> Dict[str, Any]:
        """Train global fallback pure MF and per-community pure MF models."""
        u_arr = np.asarray(users, dtype=np.int32)
        i_arr = np.asarray(items, dtype=np.int32)
        r_arr = np.asarray(ratings, dtype=np.float32)

        if len(r_arr) == 0:
            raise ValueError("Cannot train CentralizedLCCFBaseline on empty ratings.")

        self.train_mean = float(np.mean(r_arr))
        user_comm, item_comm = self._detect_bipartite_communities(u_arr, i_arr, r_arr)

        # Global Pure MF model (used for cross-community test edges and tiny communities)
        self.global_model = MatrixFactorization(
            num_users=self.num_users,
            num_items=self.num_items,
            latent_dim=self.latent_dim,
            learning_rate=self.learning_rate,
            reg_u=self.reg,
            reg_v=self.reg,
            batch_size=self.batch_size,
            enable_user_community_bias=False,
            use_biases=False,
            init_scale=self.init_scale,
            random_state=self.seed,
        )
        self.global_model.fit(u_arr, i_arr, r_arr, epochs=self.epochs, shuffle=True)

        # Per-community Pure MF models on intra-community submatrices R_c
        same_comm_mask = user_comm[u_arr] == item_comm[i_arr]
        self.intra_community_ratio = float(np.mean(same_comm_mask))

        self.community_models = {}
        active_comms = np.unique(user_comm[u_arr[same_comm_mask]])
        for cid in active_comms.tolist():
            c_mask = same_comm_mask & (user_comm[u_arr] == cid)
            cu = u_arr[c_mask]
            ci = i_arr[c_mask]
            cr = r_arr[c_mask]
            if len(cr) < self.min_community_ratings:
                continue

            uniq_u = np.unique(cu)
            uniq_i = np.unique(ci)
            u_to_local = {int(u): idx for idx, u in enumerate(uniq_u.tolist())}
            i_to_local = {int(i): idx for idx, i in enumerate(uniq_i.tolist())}

            lu = np.asarray([u_to_local[int(u)] for u in cu], dtype=np.int32)
            li = np.asarray([i_to_local[int(i)] for i in ci], dtype=np.int32)

            sub_mf = MatrixFactorization(
                num_users=len(uniq_u),
                num_items=len(uniq_i),
                latent_dim=self.latent_dim,
                learning_rate=self.learning_rate,
                reg_u=self.reg,
                reg_v=self.reg,
                batch_size=min(self.batch_size, max(1, len(cr) // 4)),
                enable_user_community_bias=False,
                use_biases=False,
                init_scale=self.init_scale,
                random_state=self.seed + int(cid) + 1,
            )
            sub_mf.fit(lu, li, cr, epochs=self.epochs, shuffle=True)
            self.community_models[int(cid)] = (u_to_local, i_to_local, sub_mf)

        return {
            "num_communities": self.num_communities,
            "trained_submatrices": len(self.community_models),
            "intra_community_ratio": self.intra_community_ratio,
            "clustering_quality": self.clustering_quality,
        }

    def predict_batch(
        self,
        users: np.ndarray,
        items: np.ndarray,
        clip_range: Optional[Tuple[float, float]] = (1.0, 5.0),
    ) -> np.ndarray:
        """Predict test ratings using community MF for intra-community edges and global MF fallback."""
        if self.global_model is None or self.user_comm is None or self.item_comm is None:
            raise RuntimeError("CentralizedLCCFBaseline must be fit() before calling predict_batch().")

        u_arr = np.asarray(users, dtype=np.int32)
        i_arr = np.asarray(items, dtype=np.int32)

        preds = self.global_model.predict_batch(
            u_arr,
            i_arr,
            clip_range=None,
            fallback_mean=self.train_mean,
        ).astype(np.float32)

        # Override with community-specific submatrix predictions where u and i share a trained community
        for idx in range(len(u_arr)):
            u_id = int(u_arr[idx])
            i_id = int(i_arr[idx])
            cu = int(self.user_comm[u_id])
            ci = int(self.item_comm[i_id])
            if cu == ci and cu in self.community_models:
                u_map, i_map, sub_mf = self.community_models[cu]
                lu = u_map.get(u_id)
                li = i_map.get(i_id)
                if lu is not None and li is not None:
                    preds[idx] = np.float32(sub_mf.predict(lu, li, clip_range=None))

        if clip_range is not None:
            np.clip(preds, clip_range[0], clip_range[1], out=preds)
        return preds

    def evaluate(
        self,
        data_dir: Union[str, Path],
        evaluator: Optional[Evaluator] = None,
    ) -> Dict[str, Any]:
        """Train on 80k train ratings and evaluate on 20k test split."""
        t0 = time.time()
        d_path = Path(data_dir).resolve()
        ev = evaluator or Evaluator(test_db_path=d_path / "test.db", data_dir=d_path)
        u_tr, i_tr, r_tr = load_centralized_train_samples(d_path)
        fit_meta = self.fit(u_tr, i_tr, r_tr)
        preds = self.predict_batch(ev.test_users, ev.test_items, clip_range=ev.clip_range)
        metrics = ev.evaluate_predictions(preds)
        metrics["runtime_seconds"] = round(time.time() - t0, 4)
        metrics["metadata"] = fit_meta
        return metrics


class CentralizedBiasedMFBaseline:
    """
    Single-machine Biased Matrix Factorization Baseline (mu + b_u + b_i + u_u^T v_i).
    """

    def __init__(
        self,
        num_users: int = DEFAULT_NUM_USERS,
        num_items: int = DEFAULT_NUM_ITEMS,
        latent_dim: int = DEFAULT_LATENT_DIM,
        learning_rate: float = 0.005,
        lr_decay: float = 0.92,
        reg_u: float = 0.05,
        reg_v: float = 0.05,
        reg_bu: float = 0.05,
        reg_bi: float = 0.05,
        rounds: int = 20,
        epochs_per_round: int = 5,
        batch_size: int = 32,
        init_scale: float = DEFAULT_INIT_SCALE,
        seed: int = 42,
    ) -> None:
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.latent_dim = int(latent_dim)
        self.learning_rate = float(learning_rate)
        self.lr_decay = float(lr_decay)
        self.reg_u = float(reg_u)
        self.reg_v = float(reg_v)
        self.reg_bu = float(reg_bu)
        self.reg_bi = float(reg_bi)
        self.rounds = int(rounds)
        self.epochs_per_round = int(epochs_per_round)
        self.batch_size = max(1, int(batch_size))
        self.init_scale = float(init_scale)
        self.seed = int(seed)

        self.model: Optional[MatrixFactorization] = None
        self.train_mean: float = 3.5

    def fit(
        self,
        users: np.ndarray,
        items: np.ndarray,
        ratings: np.ndarray,
    ) -> List[float]:
        """Train single-machine Biased MF across configured rounds x epochs_per_round."""
        u_arr = np.asarray(users, dtype=np.int32)
        i_arr = np.asarray(items, dtype=np.int32)
        r_arr = np.asarray(ratings, dtype=np.float32)
        if len(r_arr) == 0:
            raise ValueError("Cannot train CentralizedBiasedMFBaseline on empty ratings.")

        self.train_mean = float(np.mean(r_arr))
        self.model = MatrixFactorization(
            num_users=self.num_users,
            num_items=self.num_items,
            latent_dim=self.latent_dim,
            learning_rate=self.learning_rate,
            reg_u=self.reg_u,
            reg_v=self.reg_v,
            reg_bu=self.reg_bu,
            reg_bi=self.reg_bi,
            batch_size=self.batch_size,
            enable_user_community_bias=False,
            use_biases=True,
            init_scale=self.init_scale,
            lr_decay=self.lr_decay,
            random_state=self.seed,
        )

        losses: List[float] = []
        for r in range(1, self.rounds + 1):
            round_losses = self.model.fit(
                u_arr,
                i_arr,
                r_arr,
                epochs=self.epochs_per_round,
                shuffle=True,
                round_num=r,
            )
            losses.extend(round_losses)
        return losses

    def predict_batch(
        self,
        users: np.ndarray,
        items: np.ndarray,
        clip_range: Optional[Tuple[float, float]] = (1.0, 5.0),
    ) -> np.ndarray:
        """Predict ratings using trained single-machine Biased MF."""
        if self.model is None:
            raise RuntimeError("CentralizedBiasedMFBaseline must be fit() before calling predict_batch().")
        return self.model.predict_batch(
            users,
            items,
            clip_range=clip_range,
            fallback_mean=self.train_mean,
        )

    def evaluate(
        self,
        data_dir: Union[str, Path],
        evaluator: Optional[Evaluator] = None,
    ) -> Dict[str, Any]:
        """Train on 80k train ratings and evaluate on 20k test split."""
        t0 = time.time()
        d_path = Path(data_dir).resolve()
        ev = evaluator or Evaluator(test_db_path=d_path / "test.db", data_dir=d_path)
        u_tr, i_tr, r_tr = load_centralized_train_samples(d_path)
        self.fit(u_tr, i_tr, r_tr)
        preds = self.predict_batch(ev.test_users, ev.test_items, clip_range=ev.clip_range)
        metrics = ev.evaluate_predictions(preds)
        metrics["runtime_seconds"] = round(time.time() - t0, 4)
        return metrics
