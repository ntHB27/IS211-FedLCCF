"""
Evaluation Subsystem for Fed-LCCF Recommendation System.

Provides comprehensive, reproducible test set evaluation on MovieLens 100K:
- Loads the 20,000-rating stratified test set from test.db.
- Partitions test ratings by client ownership (T_k = {(u, i, r) in T | u in U_k}).
- Computes Global RMSE and MAE (including private Phase 3 user-community affinities B_{u, C(i)}):
    r_hat_{u,i} = clip(u_u^T v_i [+ B_{u, C(i)}], 1.0, 5.0)
- Computes per-client RMSE and MAE for Clients 1 to 4.
- Computes dedicated Cold-Start Item RMSE/MAE (locally unobserved items n_{k,i} == 0)
  and Rare Item RMSE/MAE (globally rare items N_i <= 10).
"""

from pathlib import Path
import sqlite3
from typing import Any, Dict, Optional, Set, Tuple, Union

import numpy as np

DEFAULT_NUM_USERS = 943
DEFAULT_NUM_ITEMS = 1682
DEFAULT_CLIP_RANGE = (1.0, 5.0)


class Evaluator:
    """
    Evaluation engine for benchmark assessment against test.db.
    """

    def __init__(
        self,
        test_db_path: Optional[Union[str, Path]] = None,
        data_dir: Optional[Union[str, Path]] = None,
        clip_range: Optional[Tuple[float, float]] = DEFAULT_CLIP_RANGE,
    ) -> None:
        self.clip_range = clip_range

        prototype_dir = Path(__file__).resolve().parent.parent
        default_data_dir = prototype_dir / "data"

        if test_db_path is not None:
            self.test_db_path = Path(test_db_path).resolve()
        else:
            self.test_db_path = (default_data_dir / "test.db").resolve()

        if data_dir is not None:
            self.data_dir = Path(data_dir).resolve()
        else:
            self.data_dir = self.test_db_path.parent

        if not self.test_db_path.exists():
            raise FileNotFoundError(f"Test database not found at: {self.test_db_path}")

        self.test_users, self.test_items, self.test_ratings = self._load_test_data()
        self.num_test_samples = len(self.test_ratings)

        self.client_users: Dict[int, Set[int]] = {}
        self.client_test_indices: Dict[int, np.ndarray] = {}
        self.client_mean_ratings: Dict[int, float] = {}
        self.client_observed_items: Dict[int, Set[int]] = {}
        self.global_item_counts: np.ndarray = np.zeros(DEFAULT_NUM_ITEMS, dtype=np.int32)
        self.cold_start_test_mask: np.ndarray = np.zeros(self.num_test_samples, dtype=bool)
        self.rare_item_test_mask: np.ndarray = np.zeros(self.num_test_samples, dtype=bool)
        self.global_train_mean: float = 3.52986

        self._load_client_metadata()

    def _load_test_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load ratings from test.db into contiguous numpy arrays."""
        conn = sqlite3.connect(str(self.test_db_path))
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT user_id, item_id, rating FROM ratings ORDER BY user_id, item_id;")
            rows = cursor.fetchall()
        finally:
            conn.close()

        n = len(rows)
        users = np.empty(n, dtype=np.int32)
        items = np.empty(n, dtype=np.int32)
        ratings = np.empty(n, dtype=np.float32)

        for idx, (u, i, r) in enumerate(rows):
            users[idx] = u
            items[idx] = i
            ratings[idx] = r

        return users, items, ratings

    def _load_client_metadata(self) -> None:
        """Inspect client databases to map users, observed items, cold-start masks, and mean ratings."""
        total_train_sum = 0.0
        total_train_count = 0

        for cid in range(1, 5):
            db_path = self.data_dir / f"client_{cid}.db"
            if not db_path.exists():
                self.client_users[cid] = set()
                self.client_test_indices[cid] = np.array([], dtype=np.int64)
                self.client_mean_ratings[cid] = 3.5
                self.client_observed_items[cid] = set()
                continue

            conn = sqlite3.connect(str(db_path))
            try:
                cursor = conn.cursor()
                cursor.execute("SELECT DISTINCT user_id FROM ratings;")
                u_set = set(int(r[0]) for r in cursor.fetchall())
                self.client_users[cid] = u_set

                cursor.execute("SELECT item_id, COUNT(*) FROM ratings GROUP BY item_id;")
                item_rows = cursor.fetchall()
                obs_set = set()
                for item_id, cnt in item_rows:
                    iid = int(item_id)
                    obs_set.add(iid)
                    if 0 <= iid < DEFAULT_NUM_ITEMS:
                        self.global_item_counts[iid] += int(cnt)
                self.client_observed_items[cid] = obs_set

                cursor.execute("SELECT AVG(rating), COUNT(*) FROM ratings;")
                c_avg, c_cnt = cursor.fetchone()
                avg_val = float(c_avg) if c_avg is not None else 3.5
                self.client_mean_ratings[cid] = avg_val
                if c_cnt:
                    total_train_sum += avg_val * c_cnt
                    total_train_count += c_cnt
            finally:
                conn.close()

            if len(self.client_users[cid]) > 0:
                mask = np.isin(self.test_users, list(self.client_users[cid]))
                idx_c = np.where(mask)[0]
                self.client_test_indices[cid] = idx_c
                if len(idx_c) > 0:
                    local_obs_list = list(self.client_observed_items[cid])
                    is_obs = np.isin(self.test_items[idx_c], local_obs_list)
                    self.cold_start_test_mask[idx_c[~is_obs]] = True
            else:
                self.client_test_indices[cid] = np.array([], dtype=np.int64)

        if total_train_count > 0:
            self.global_train_mean = float(total_train_sum / total_train_count)

        self.rare_item_test_mask = self.global_item_counts[self.test_items] <= 10

    # --------------------------------------------------------------------------
    # Metrics
    # --------------------------------------------------------------------------

    @staticmethod
    def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Root Mean Squared Error (RMSE)."""
        t = np.asarray(y_true, dtype=np.float64)
        p = np.asarray(y_pred, dtype=np.float64)
        if len(t) == 0:
            return 0.0
        return float(np.sqrt(np.mean((t - p) ** 2)))

    @staticmethod
    def compute_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate Mean Absolute Error (MAE)."""
        t = np.asarray(y_true, dtype=np.float64)
        p = np.asarray(y_pred, dtype=np.float64)
        if len(t) == 0:
            return 0.0
        return float(np.mean(np.abs(t - p)))

    def compute_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
        """Return (rmse, mae) tuple."""
        return self.compute_rmse(y_true, y_pred), self.compute_mae(y_true, y_pred)

    # --------------------------------------------------------------------------
    # Prediction Generation
    # --------------------------------------------------------------------------

    def predict_client_partition(
        self,
        client_id: int,
        user_factors: np.ndarray,
        item_factors: np.ndarray,
        fallback_mode: str = "item_or_mean",
        user_community_bias: Optional[np.ndarray] = None,
        item_comm_idx: Optional[np.ndarray] = None,
        global_bias: float = 0.0,
        user_biases: Optional[np.ndarray] = None,
        item_biases: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Generate predictions for client_id's partition of test ratings.
        """
        indices = self.client_test_indices.get(client_id)
        if indices is None or len(indices) == 0:
            return np.array([], dtype=np.float32)

        u_sub = self.test_users[indices]
        i_sub = self.test_items[indices]

        raw_preds = np.sum(user_factors[u_sub] * item_factors[i_sub], axis=1).astype(np.float32)

        if global_bias != 0.0:
            raw_preds = raw_preds + np.float32(global_bias)
        if user_biases is not None:
            raw_preds = raw_preds + np.asarray(user_biases, dtype=np.float32)[u_sub]
        if item_biases is not None:
            raw_preds = raw_preds + np.asarray(item_biases, dtype=np.float32)[i_sub]

        if user_community_bias is not None and item_comm_idx is not None:
            cb = item_comm_idx[i_sub]
            valid_c = cb >= 0
            if np.all(valid_c):
                raw_preds = raw_preds + user_community_bias[u_sub, cb]
            elif np.any(valid_c):
                raw_preds[valid_c] += user_community_bias[u_sub[valid_c], cb[valid_c]]

        if fallback_mode == "client_mean_unobserved":
            local_obs = self.client_observed_items.get(client_id, set())
            fallback_val = self.client_mean_ratings.get(client_id, self.global_train_mean)
            if len(local_obs) > 0:
                unobs_mask = ~np.isin(i_sub, list(local_obs))
                raw_preds[unobs_mask] = np.float32(fallback_val)
            else:
                raw_preds.fill(np.float32(fallback_val))

        elif fallback_mode == "item_or_mean":
            item_norms = np.linalg.norm(item_factors[i_sub], axis=1)
            uninit_mask = item_norms < 1e-5
            if np.any(uninit_mask):
                fallback_val = self.client_mean_ratings.get(client_id, self.global_train_mean)
                raw_preds[uninit_mask] = np.float32(fallback_val)

        if self.clip_range is not None:
            np.clip(raw_preds, self.clip_range[0], self.clip_range[1], out=raw_preds)

        return raw_preds.astype(np.float32)

    # --------------------------------------------------------------------------
    # High-Level Evaluation API
    # --------------------------------------------------------------------------

    def evaluate_client(
        self,
        client_id: int,
        user_factors: np.ndarray,
        item_factors: np.ndarray,
        fallback_mode: str = "item_or_mean",
        global_bias: float = 0.0,
        user_biases: Optional[np.ndarray] = None,
        item_biases: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """Evaluate RMSE and MAE on client_id's test partition."""
        indices = self.client_test_indices.get(client_id, np.array([], dtype=np.int64))
        if len(indices) == 0:
            return {"rmse": 0.0, "mae": 0.0, "count": 0}

        y_true = self.test_ratings[indices]
        y_pred = self.predict_client_partition(
            client_id=client_id,
            user_factors=user_factors,
            item_factors=item_factors,
            fallback_mode=fallback_mode,
            global_bias=global_bias,
            user_biases=user_biases,
            item_biases=item_biases,
        )

        rmse, mae = self.compute_metrics(y_true, y_pred)
        return {"rmse": rmse, "mae": mae, "count": len(y_true)}

    def evaluate_predictions(self, all_preds: np.ndarray) -> Dict[str, float]:
        """
        Evaluate a precomputed vector of predictions aligned with self.test_ratings
        across Global, Client 1..4, Cold-Start, and Rare-Item subsets.
        """
        preds = np.asarray(all_preds, dtype=np.float32).copy()
        if preds.shape != (self.num_test_samples,):
            raise ValueError(
                f"Invalid predictions shape {preds.shape}; expected ({self.num_test_samples},)"
            )
        if self.clip_range is not None:
            np.clip(preds, self.clip_range[0], self.clip_range[1], out=preds)

        results: Dict[str, float] = {}
        for cid in range(1, 5):
            indices_k = self.client_test_indices.get(cid, np.array([], dtype=np.int64))
            if len(indices_k) == 0:
                continue
            rmse_k, mae_k = self.compute_metrics(self.test_ratings[indices_k], preds[indices_k])
            results[f"client_{cid}_rmse"] = rmse_k
            results[f"client_{cid}_mae"] = mae_k

        g_rmse, g_mae = self.compute_metrics(self.test_ratings, preds)
        results["global_rmse"] = g_rmse
        results["global_mae"] = g_mae

        if np.any(self.cold_start_test_mask):
            cs_rmse, cs_mae = self.compute_metrics(
                self.test_ratings[self.cold_start_test_mask],
                preds[self.cold_start_test_mask],
            )
            results["cold_item_rmse"] = cs_rmse
            results["cold_item_mae"] = cs_mae

        if np.any(self.rare_item_test_mask):
            rare_rmse, rare_mae = self.compute_metrics(
                self.test_ratings[self.rare_item_test_mask],
                preds[self.rare_item_test_mask],
            )
            results["rare_item_rmse"] = rare_rmse
            results["rare_item_mae"] = rare_mae

        return results

    def evaluate_models(
        self,
        client_models: Dict[int, Any],
        global_item_factors: Optional[np.ndarray] = None,
        is_local_only: bool = False,
        global_item_biases: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Evaluate all 4 clients, global test performance, and Cold-Start / Rare-Item RMSE.
        """
        all_preds = np.zeros(self.num_test_samples, dtype=np.float32)
        results: Dict[str, float] = {}

        fallback = "client_mean_unobserved" if is_local_only else "item_or_mean"

        for cid in range(1, 5):
            model_obj = client_models.get(cid)
            if model_obj is None:
                continue

            core_model = model_obj.model if hasattr(model_obj, "model") else model_obj

            if hasattr(core_model, "get_user_factors_for_testing"):
                u_mat = core_model.get_user_factors_for_testing()
            elif hasattr(core_model, "_user_factors"):
                u_mat = core_model._user_factors
            else:
                raise AttributeError(f"Cannot extract user factors from model for client {cid}")

            uc_bias = None
            item_comm = None
            if not is_local_only and hasattr(core_model, "get_user_community_bias_for_testing"):
                uc_info = core_model.get_user_community_bias_for_testing()
                if uc_info is not None:
                    uc_bias, item_comm = uc_info

            if global_item_factors is not None and not is_local_only:
                v_mat = global_item_factors
            elif not is_local_only and hasattr(core_model, "get_global_item_factors"):
                v_mat = core_model.get_global_item_factors()
            elif hasattr(core_model, "get_item_factors"):
                v_mat = core_model.get_item_factors()
            elif hasattr(core_model, "_item_factors"):
                v_mat = core_model._item_factors
            else:
                v_mat = global_item_factors

            use_biases = bool(getattr(core_model, "use_biases", False))
            g_bias = 0.0
            u_biases: Optional[np.ndarray] = None
            i_biases: Optional[np.ndarray] = None
            if use_biases:
                g_bias = float(getattr(core_model, "_global_bias", 0.0))
                if hasattr(core_model, "get_user_biases_for_testing"):
                    u_biases = core_model.get_user_biases_for_testing()
                elif hasattr(core_model, "_user_biases"):
                    u_biases = core_model._user_biases

                if global_item_biases is not None and not is_local_only:
                    i_biases = global_item_biases
                elif not is_local_only and hasattr(core_model, "get_global_item_biases"):
                    i_biases = core_model.get_global_item_biases()
                elif hasattr(core_model, "get_item_biases"):
                    i_biases = core_model.get_item_biases()
                elif hasattr(core_model, "_item_biases"):
                    i_biases = core_model._item_biases

            preds_k = self.predict_client_partition(
                client_id=cid,
                user_factors=u_mat,
                item_factors=v_mat,
                fallback_mode=fallback,
                user_community_bias=uc_bias,
                item_comm_idx=item_comm,
                global_bias=g_bias,
                user_biases=u_biases,
                item_biases=i_biases,
            )

            indices_k = self.client_test_indices[cid]
            all_preds[indices_k] = preds_k

            y_k = self.test_ratings[indices_k]
            rmse_k, mae_k = self.compute_metrics(y_k, preds_k)
            results[f"client_{cid}_rmse"] = rmse_k
            results[f"client_{cid}_mae"] = mae_k

        # Global metrics across all 20,000 test ratings
        g_rmse, g_mae = self.compute_metrics(self.test_ratings, all_preds)
        results["global_rmse"] = g_rmse
        results["global_mae"] = g_mae

        # Dedicated Cold-Start & Rare-Item evaluation subsets
        if np.any(self.cold_start_test_mask):
            cs_rmse, cs_mae = self.compute_metrics(
                self.test_ratings[self.cold_start_test_mask],
                all_preds[self.cold_start_test_mask],
            )
            results["cold_item_rmse"] = cs_rmse
            results["cold_item_mae"] = cs_mae

        if np.any(self.rare_item_test_mask):
            rare_rmse, rare_mae = self.compute_metrics(
                self.test_ratings[self.rare_item_test_mask],
                all_preds[self.rare_item_test_mask],
            )
            results["rare_item_rmse"] = rare_rmse
            results["rare_item_mae"] = rare_mae

        return results

    def get_client_users(self, client_id: int) -> Set[int]:
        """Return the set of user IDs assigned to client_id."""
        return set(self.client_users.get(client_id, set()))

    def __repr__(self) -> str:
        return (
            f"Evaluator(test_db='{self.test_db_path.name}', "
            f"test_samples={self.num_test_samples}, "
            f"clients={list(self.client_users.keys())})"
        )
