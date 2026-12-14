"""
Federated Client Agent for Fed-LCCF.

Simulates a local client worker participating in the 20-round Federated Learning protocol:
1. Loads client-specific SQLite partition ratings via ClientDataLoader.
2. Manages local MatrixFactorization instance with adaptive L2 regularization,
   optional Differential Privacy (L2 clipping + Gaussian noise), and Phase 3
   private user-community affinities.
3. Coordinates HTTP communication (with Keep-Alive connection pooling, GZip compression,
   and optional Sparse Upload of observed items only) with the FastAPI server.
"""

import argparse
import gzip
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import urllib.error
import urllib.parse
import urllib.request

# Ensure repo root is in sys.path when script is executed directly
_CURRENT_DIR = Path(__file__).resolve().parent
_WORKSPACE_ROOT = _CURRENT_DIR.parent
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

import numpy as np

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
from data.client_data_loader import ClientDataLoader

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

logger = logging.getLogger("FederatedClientAgent")


class FederatedClientAgent:
    """
    Autonomous client worker agent for Federated Collaborative Filtering.
    """

    def __init__(
        self,
        client_id: int,
        db_path: Union[str, Path],
        server_url: str = "http://127.0.0.1:8000",
        rounds: int = 20,
        epochs_per_round: int = DEFAULT_EPOCHS_PER_ROUND,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        latent_dim: int = DEFAULT_LATENT_DIM,
        num_users: int = DEFAULT_NUM_USERS,
        num_items: int = DEFAULT_NUM_ITEMS,
        sparse_upload: bool = False,
        dp_clip_norm: Optional[float] = None,
        dp_noise_sigma: float = 0.0,
        random_state: Optional[int] = 42,
        poll_interval: float = 1.0,
        poll_timeout: float = 120.0,
        http_timeout: float = 30.0,
        init_scale: float = DEFAULT_INIT_SCALE,
        use_biases: bool = True,
        reg_u: Optional[float] = None,
        reg_v: Optional[float] = None,
        reg_bu: Optional[float] = None,
        reg_bi: Optional[float] = None,
        lambda_anchor: float = DEFAULT_LAMBDA_ANCHOR,
        enable_user_community_bias: bool = True,
        fedprox_mu: float = 0.0,
        lr_decay: float = 1.0,
        dp_bias_clip_norm: Optional[float] = None,
        dp_count_sigma: float = 0.0,
        test_db_path: Optional[Union[str, Path]] = None,
        telemetry_out: Optional[Union[str, Path]] = None,
        model_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.client_id = int(client_id)
        self.db_path = Path(db_path).resolve()
        self.server_url = server_url.rstrip("/")
        self.rounds = int(rounds)
        self.epochs_per_round = int(epochs_per_round)
        self.learning_rate = float(learning_rate)
        self.latent_dim = int(latent_dim)
        self.num_users = int(num_users)
        self.num_items = int(num_items)
        self.sparse_upload = bool(sparse_upload)
        self.dp_clip_norm = dp_clip_norm
        self.dp_bias_clip_norm = dp_bias_clip_norm
        self.dp_noise_sigma = float(dp_noise_sigma)
        self.dp_count_sigma = float(dp_count_sigma)
        self.random_state = random_state
        self.poll_interval = float(poll_interval)
        self.poll_timeout = float(poll_timeout)
        self.http_timeout = float(http_timeout)
        self.init_scale = float(init_scale)
        self.use_biases = bool(use_biases)
        self.lambda_anchor = float(lambda_anchor)
        self.enable_user_community_bias = bool(enable_user_community_bias)
        self.fedprox_mu = float(fedprox_mu)
        self.lr_decay = float(lr_decay)
        self.test_db_path = Path(test_db_path).resolve() if test_db_path is not None else None
        self.telemetry_out = Path(telemetry_out).resolve() if telemetry_out is not None else None
        env_mdir = os.environ.get("FEDLCCF_MODEL_DIR")
        if model_dir is not None:
            self.model_dir = Path(model_dir).resolve()
        elif env_mdir:
            self.model_dir = Path(env_mdir).resolve()
        else:
            self.model_dir = (self.db_path.parent / "models").resolve()

        # Persistent HTTP session for connection reuse & transparent GZip decompression
        self._session = requests.Session() if HAS_REQUESTS else None
        if self._session is not None:
            self._session.headers.update({"Accept-Encoding": "gzip, deflate"})

        # Initialize data loader and load partition
        self.loader = ClientDataLoader(self.db_path)
        self.users, self.items, self.ratings = self.loader.get_train_samples()
        self.interaction_counts = self.loader.get_interaction_counts(num_items=self.num_items)
        self.missing_item_ids = self.loader.get_missing_item_ids(num_items=self.num_items)
        self._train_mean_rating = float(np.mean(self.ratings)) if len(self.ratings) > 0 else 3.5

        # Initialize local Matrix Factorization model with adaptive lambda_k, biases, FedProx, and optional DP
        self.model = MatrixFactorization(
            num_users=self.num_users,
            num_items=self.num_items,
            latent_dim=self.latent_dim,
            learning_rate=self.learning_rate,
            reg_u=reg_u,
            reg_v=reg_v,
            client_id=self.client_id,
            lambda_anchor=self.lambda_anchor,
            enable_user_community_bias=self.enable_user_community_bias,
            dp_clip_norm=self.dp_clip_norm,
            dp_noise_sigma=self.dp_noise_sigma,
            random_state=self.random_state,
            init_scale=self.init_scale,
            use_biases=self.use_biases,
            reg_bu=reg_bu,
            reg_bi=reg_bi,
            fedprox_mu=self.fedprox_mu,
            lr_decay=self.lr_decay,
            dp_bias_clip_norm=self.dp_bias_clip_norm,
            dp_count_sigma=self.dp_count_sigma,
        )
        self.model.set_interaction_counts(self.interaction_counts)

        # Phase 3 state (received at end of round r, applied at start of round r + 1 before fit)
        self.community_map: Optional[Dict[str, int]] = None
        self.centroids: Optional[Dict[str, List[float]]] = None
        self.bias_centroids: Optional[Dict[str, float]] = None

        # Local per-client test split cache (never touches shared test.db)
        self._test_data_cache: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

        # Telemetry & network byte tracking
        self.round_history: List[Dict[str, Any]] = []
        self._last_upload_bytes: int = -1
        self._last_upload_duration_s: float = 0.0
        self._last_download_bytes: int = -1
        self._last_download_duration_s: float = 0.0
        self._final_eval_metrics: Optional[Dict[str, Any]] = None

    # --------------------------------------------------------------------------
    # Network Layer Helpers
    # --------------------------------------------------------------------------

    def _http_get(self, endpoint: str) -> Tuple[int, Optional[Dict[str, Any]]]:
        """Perform HTTP GET request with Keep-Alive session and GZip support."""
        url = f"{self.server_url}{endpoint}"
        if self._session is not None:
            try:
                resp = self._session.get(url, timeout=self.http_timeout)
                if resp.status_code == 200:
                    self._last_download_bytes = len(resp.content)
                    return resp.status_code, resp.json()
                return resp.status_code, None
            except Exception as e:
                logger.debug("requests GET %s failed: %s", url, e)
                return 0, None

        req = urllib.request.Request(
            url,
            headers={"Accept": "application/json", "Accept-Encoding": "gzip"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.http_timeout) as response:
                status = response.getcode()
                raw_bytes = response.read()
                self._last_download_bytes = len(raw_bytes)
                if response.headers.get("Content-Encoding", "").lower() == "gzip":
                    raw_bytes = gzip.decompress(raw_bytes)
                return status, json.loads(raw_bytes.decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, None
        except Exception as e:
            logger.debug("urllib GET %s failed: %s", url, e)
            return 0, None

    def _http_post(self, endpoint: str, data: Dict[str, Any]) -> Tuple[int, Optional[Dict[str, Any]]]:
        """Perform HTTP POST request with Keep-Alive session."""
        url = f"{self.server_url}{endpoint}"
        json_bytes = json.dumps(data).encode("utf-8")
        self._last_upload_bytes = len(json_bytes)
        if self._session is not None:
            try:
                resp = self._session.post(
                    url,
                    data=json_bytes,
                    headers={"Content-Type": "application/json"},
                    timeout=self.http_timeout,
                )
                if resp.status_code in (200, 201):
                    try:
                        return resp.status_code, resp.json()
                    except Exception:
                        return resp.status_code, {}
                return resp.status_code, None
            except Exception as e:
                logger.debug("requests POST %s failed: %s", url, e)
                return 0, None

        req = urllib.request.Request(
            url,
            data=json_bytes,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.http_timeout) as response:
                status = response.getcode()
                body = response.read().decode("utf-8")
                return status, json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            return e.code, None
        except Exception as e:
            logger.debug("urllib POST %s failed: %s", url, e)
            return 0, None

    # --------------------------------------------------------------------------
    # Protocol Operations
    # --------------------------------------------------------------------------

    def pull_global_factors(
        self,
        round_num: int,
        poll: bool = True,
    ) -> Optional[Dict[str, Any]]:
        """Pull global aggregated factors from the server for round_num."""
        endpoint = f"/api/v1/fl/get_global_factors/{round_num}?poll=true" if poll else f"/api/v1/fl/get_global_factors/{round_num}"
        start_time = time.time()

        while True:
            self._last_download_bytes = -1
            status, payload = self._http_get(endpoint)
            if status == 200 and payload is not None:
                self._last_download_duration_s = time.time() - start_time
                if self._last_download_bytes < 0:
                    self._last_download_bytes = len(json.dumps(payload).encode("utf-8"))
                return payload

            if not poll:
                self._last_download_duration_s = time.time() - start_time
                if self._last_download_bytes < 0:
                    self._last_download_bytes = 0
                return None

            elapsed = time.time() - start_time
            if elapsed >= self.poll_timeout:
                self._last_download_duration_s = elapsed
                if self._last_download_bytes < 0:
                    self._last_download_bytes = 0
                logger.warning(
                    "Client %d timed out after %.1fs awaiting global factors for round %d",
                    self.client_id,
                    elapsed,
                    round_num,
                )
                return None

            time.sleep(self.poll_interval)

    def upload_factors(self, round_num: int) -> bool:
        """Package local item factor updates (dense or sparse) and upload to server."""
        payload = self.model.get_upload_payload_dict(
            round_num=round_num,
            client_id=self.client_id,
            sparse=self.sparse_upload,
        )
        endpoint = "/api/v1/fl/upload_factors"
        t_start = time.time()
        self._last_upload_bytes = -1
        status, _ = self._http_post(endpoint, payload)
        self._last_upload_duration_s = time.time() - t_start
        if self._last_upload_bytes < 0:
            self._last_upload_bytes = len(json.dumps(payload).encode("utf-8"))
        return status in (200, 201)

    # --------------------------------------------------------------------------
    # Federated Execution Loop
    # --------------------------------------------------------------------------

    def _resolve_test_db_path(self) -> Optional[Path]:
        """
        Resolve this client's isolated per-client test SQLite database.

        Never opens shared global test.db or any other client's database.
        """
        if self.test_db_path is not None:
            return self.test_db_path if self.test_db_path.exists() else None
        candidate = (self.db_path.parent / f"client_{self.client_id}_test.db").resolve()
        return candidate if candidate.exists() else None

    def _write_telemetry(self) -> None:
        """Persist per-round convergence and network telemetry to JSON if configured."""
        if self.telemetry_out is None:
            return
        self.telemetry_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "client_id": self.client_id,
            "db_path": str(self.db_path),
            "test_db_path": str(self._resolve_test_db_path()) if self._resolve_test_db_path() is not None else None,
            "rounds": list(self.round_history),
            "final_evaluation": self._final_eval_metrics,
        }
        tmp_path = self.telemetry_out.with_suffix(self.telemetry_out.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        tmp_path.replace(self.telemetry_out)

    def run_round(self, round_num: int) -> Dict[str, Any]:
        """Execute a single communication round of the federated protocol."""
        round_start = time.time()
        extra_download_bytes = 0
        extra_download_duration = 0.0

        if round_num == 1:
            r0_data = self.pull_global_factors(0, poll=False)
            extra_download_bytes = max(0, int(self._last_download_bytes))
            extra_download_duration = float(self._last_download_duration_s)
            if r0_data is not None:
                factors = r0_data.get("global_factors")
                if factors is None:
                    factors = r0_data.get("factors")
                biases = r0_data.get("global_biases")
                if factors is not None:
                    f_arr = np.asarray(factors, dtype=np.float32)
                    b_arr = np.asarray(biases, dtype=np.float32) if biases is not None else None
                    self.model.set_global_factors(f_arr, item_biases=b_arr)
                    self.model.set_item_factors(f_arr)
                    if b_arr is not None:
                        self.model.set_item_biases(b_arr)
                    self.model.set_proximal_reference(f_arr, b_arr)
                    logger.info("Client %d initialized with Round 0 global factors", self.client_id)

            self.model.initialize_unobserved_items_mean(interaction_counts=self.interaction_counts)

        # Apply Leiden community info received from previous round right before fit()
        if self.community_map is not None and self.centroids is not None:
            self.model.set_community_info(
                community_map=self.community_map,
                centroids=self.centroids,
                activate_anchoring=True,
                bias_centroids=self.bias_centroids,
            )

        t_train_start = time.time()
        losses = self.model.fit(
            users=self.users,
            items=self.items,
            ratings=self.ratings,
            epochs=self.epochs_per_round,
            shuffle=True,
            round_num=round_num,
        )
        train_duration = time.time() - t_train_start
        final_loss = losses[-1] if losses else 0.0

        upload_ok = self.upload_factors(round_num=round_num)
        upload_bytes = max(0, int(self._last_upload_bytes))
        upload_duration_s = float(self._last_upload_duration_s)
        if not upload_ok:
            logger.error("Client %d failed to upload factors for round %d", self.client_id, round_num)

        global_data = self.pull_global_factors(round_num=round_num, poll=True)
        download_bytes = extra_download_bytes + max(0, int(self._last_download_bytes))
        download_duration_s = extra_download_duration + float(self._last_download_duration_s)

        if global_data is not None:
            g_factors = global_data.get("global_factors")
            if g_factors is None:
                g_factors = global_data.get("factors")
            t_factors = global_data.get("training_factors")
            if t_factors is None:
                t_factors = g_factors

            g_biases = global_data.get("global_biases")
            t_biases = global_data.get("training_biases")
            if t_biases is None:
                t_biases = g_biases

            g_arr = np.asarray(g_factors, dtype=np.float32) if g_factors is not None else None
            t_arr = np.asarray(t_factors, dtype=np.float32) if t_factors is not None else None
            gb_arr = np.asarray(g_biases, dtype=np.float32) if g_biases is not None else None
            tb_arr = np.asarray(t_biases, dtype=np.float32) if t_biases is not None else None

            if g_arr is not None:
                self.model.set_global_factors(g_arr, item_biases=gb_arr)
            if t_arr is not None:
                self.model.set_item_factors(t_arr)
            if tb_arr is not None:
                self.model.set_item_biases(tb_arr)
            if t_arr is not None or tb_arr is not None:
                self.model.set_proximal_reference(t_arr, tb_arr)

            cmap = global_data.get("community_map")
            cents = global_data.get("centroids")
            bcents = global_data.get("bias_centroids")
            if cmap is not None and cents is not None:
                self.community_map = cmap
                self.centroids = cents
                self.bias_centroids = bcents
                logger.info(
                    "Client %d received Leiden community map (%d items, %d centroids)",
                    self.client_id,
                    len(cmap),
                    len(cents),
                )

        eval_metrics = self.evaluate_local_test()
        total_duration = time.time() - round_start
        round_stats = {
            "client_id": self.client_id,
            "round": int(round_num),
            "train_loss": float(final_loss),
            "test_rmse": float(eval_metrics["rmse"]) if eval_metrics is not None else None,
            "test_mae": float(eval_metrics["mae"]) if eval_metrics is not None else None,
            "cold_rmse": float(eval_metrics["cold_rmse"]) if eval_metrics is not None else None,
            "test_count": int(eval_metrics["count"]) if eval_metrics is not None else 0,
            "upload_bytes": int(upload_bytes),
            "download_bytes": int(download_bytes),
            "upload_duration_s": float(upload_duration_s),
            "download_duration_s": float(download_duration_s),
            "train_duration_s": float(train_duration),
            "total_duration_s": float(total_duration),
            "train_duration": float(train_duration),
            "total_duration": float(total_duration),
            "upload_success": bool(upload_ok),
            "has_community_map": bool(self.community_map is not None),
        }
        self.round_history.append(round_stats)
        self._write_telemetry()
        return round_stats

    def evaluate_local_test(self) -> Optional[Dict[str, float]]:
        """
        Evaluate this client's global inference model strictly on its isolated
        per-client test SQLite database (client_{k}_test.db or explicit test_db_path).
        """
        resolved_test_db = self._resolve_test_db_path()
        if resolved_test_db is None:
            return None

        try:
            if self._test_data_cache is None:
                test_loader = ClientDataLoader(resolved_test_db)
                t_users, t_items, t_ratings = test_loader.get_train_samples()
                if len(t_ratings) == 0:
                    return None
                obs_items = np.where(self.interaction_counts > 0)[0]
                cold_mask = ~np.isin(t_items, obs_items)
                self._test_data_cache = (t_users, t_items, t_ratings, cold_mask)

            t_users, t_items, t_ratings, cold_mask = self._test_data_cache
            preds = self.model.predict_batch(
                t_users,
                t_items,
                clip_range=(1.0, 5.0),
                use_global=True,
                fallback_mean=self._train_mean_rating,
            )

            y_true = t_ratings.astype(np.float64)
            y_pred = preds.astype(np.float64)
            rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
            mae = float(np.mean(np.abs(y_true - y_pred)))
            cold_rmse = (
                float(np.sqrt(np.mean((y_true[cold_mask] - y_pred[cold_mask]) ** 2)))
                if np.any(cold_mask)
                else 0.0
            )

            return {
                "rmse": rmse,
                "mae": mae,
                "cold_rmse": cold_rmse,
                "count": int(len(t_ratings)),
            }
        except Exception as e:
            logger.debug("Client %d skipped test evaluation: %s", self.client_id, e)
            return None

    def save_model_snapshot(self) -> Optional[Path]:
        """
        Persist the trained local model for the in-store recommendation API (client_ml/store_api.py).
        Contains PRIVATE user factors U, user biases b_u, and mu_k, so the file stays on-premise.
        """
        try:
            self.model_dir.mkdir(parents=True, exist_ok=True)
            uc_info = self.model.get_user_community_bias_for_testing()
            uc_bias, item_comm = uc_info if uc_info is not None else (None, None)
            out_path = self.model_dir / f"client_{self.client_id}_model.npz"
            np.savez_compressed(
                out_path,
                client_id=np.int32(self.client_id),
                rounds=np.int32(len(self.round_history)),
                user_factors=self.model.get_user_factors_for_testing(),
                item_factors=self.model.get_global_item_factors(),
                global_bias=np.float32(self.model.global_bias),
                user_biases=self.model.get_user_biases_for_testing(),
                item_biases=self.model.get_global_item_biases(),
                use_biases=np.bool_(self.model.use_biases),
                user_community_bias=uc_bias if uc_bias is not None else np.zeros((0, 0), dtype=np.float32),
                item_comm_idx=item_comm if item_comm is not None else np.zeros(0, dtype=np.int32),
            )
            logger.info("Client %d saved private model snapshot to %s", self.client_id, out_path)
            return out_path
        except Exception as e:
            logger.warning("Client %d could not save model snapshot: %s", self.client_id, e)
            return None

    def run(self) -> List[Dict[str, Any]]:
        """Execute the full federated client workflow for all configured rounds."""
        logger.info(
            "Starting FederatedClientAgent for Client %d (%d ratings, %d rounds, E=%d, biases=%s, sparse=%s, dp_sigma=%.4f)",
            self.client_id,
            len(self.ratings),
            self.rounds,
            self.epochs_per_round,
            self.use_biases,
            self.sparse_upload,
            self.dp_noise_sigma,
        )

        try:
            for r in range(1, self.rounds + 1):
                stats = self.run_round(r)
                rmse_str = f"{stats['test_rmse']:.4f}" if stats["test_rmse"] is not None else "N/A"
                logger.info(
                    "Client %d [Round %02d/%02d] Loss=%.4f | TestRMSE=%s | Train=%.2fs | Total=%.2fs",
                    self.client_id,
                    r,
                    self.rounds,
                    stats["train_loss"],
                    rmse_str,
                    stats["train_duration_s"],
                    stats["total_duration_s"],
                )

            eval_metrics = self.evaluate_local_test()
            self._final_eval_metrics = eval_metrics
            self._write_telemetry()
            if eval_metrics is not None:
                logger.info(
                    "Client %d [FINAL TEST EVAL] RMSE=%.4f | MAE=%.4f | Cold-Start RMSE=%.4f (n=%d ratings)",
                    self.client_id,
                    eval_metrics["rmse"],
                    eval_metrics["mae"],
                    eval_metrics["cold_rmse"],
                    eval_metrics["count"],
                )
            self.save_model_snapshot()
        finally:
            if self._session is not None:
                self._session.close()

        return self.round_history


def parse_args(args=None) -> argparse.Namespace:
    """Parse CLI arguments for standalone execution."""
    parser = argparse.ArgumentParser(description="Fed-LCCF Federated Client Agent")
    parser.add_argument("--client_id", "--client-id", dest="client_id", type=int, required=True, help="Client ID (1..4)")
    parser.add_argument("--db_path", "--db-path", dest="db_path", type=str, required=True, help="Path to client SQLite database")
    parser.add_argument("--server_url", "--server-url", dest="server_url", type=str, default="http://127.0.0.1:8000", help="FastAPI Server URL")
    parser.add_argument("--rounds", type=int, default=20, help="Total federated rounds")
    parser.add_argument("--epochs_per_round", "--epochs-per-round", dest="epochs_per_round", type=int, default=DEFAULT_EPOCHS_PER_ROUND, help="Local SGD epochs per round")
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE, help="SGD learning rate")
    parser.add_argument("--lr_decay", "--lr-decay", dest="lr_decay", type=float, default=1.0, help="Exponential LR decay factor per round")
    parser.add_argument("--latent_dim", "--latent-dim", dest="latent_dim", type=int, default=DEFAULT_LATENT_DIM, help="Latent factor dimension d")
    parser.add_argument("--init_scale", "--init-scale", dest="init_scale", type=float, default=DEFAULT_INIT_SCALE, help="Initialization std dev")
    parser.add_argument("--use_biases", "--use-biases", dest="use_biases", action="store_true", default=True, help="Enable Biased MF (default: True)")
    parser.add_argument("--no_biases", "--no-biases", dest="use_biases", action="store_false", help="Disable Biased MF (Pure MF mode)")
    parser.add_argument("--reg_u", "--reg-u", dest="reg_u", type=float, default=None, help="User latent factor regularization")
    parser.add_argument("--reg_v", "--reg-v", dest="reg_v", type=float, default=None, help="Item latent factor regularization")
    parser.add_argument("--reg_bu", "--reg-bu", dest="reg_bu", type=float, default=None, help="User bias regularization")
    parser.add_argument("--reg_bi", "--reg-bi", dest="reg_bi", type=float, default=None, help="Item bias regularization")
    parser.add_argument("--lambda_anchor", "--lambda-anchor", dest="lambda_anchor", type=float, default=DEFAULT_LAMBDA_ANCHOR, help="Phase 3 centroid anchoring penalty")
    parser.add_argument("--no_user_community_bias", "--no-user-community-bias", dest="enable_user_community_bias", action="store_false", default=True, help="Disable private B_{u,c} offsets")
    parser.add_argument("--fedprox_mu", "--fedprox-mu", dest="fedprox_mu", type=float, default=0.0, help="FedProx proximal penalty mu")
    parser.add_argument("--sparse_upload", "--sparse-upload", dest="sparse_upload", action="store_true", help="Upload only observed item rows")
    parser.add_argument("--dp_sigma", "--dp-sigma", dest="dp_sigma", type=float, default=0.0, help="Differential Privacy Gaussian noise sigma")
    parser.add_argument("--dp_count_sigma", "--dp-count-sigma", dest="dp_count_sigma", type=float, default=0.0, help="DP Gaussian noise sigma (count units) for uploaded item counts")
    parser.add_argument("--dp_clip_norm", "--dp-clip-norm", dest="dp_clip_norm", type=float, default=None, help="Differential Privacy L2 clipping norm")
    parser.add_argument("--dp_bias_clip_norm", "--dp-bias-clip-norm", dest="dp_bias_clip_norm", type=float, default=None, help="Differential Privacy item bias clipping norm")
    parser.add_argument("--test_db_path", "--test-db-path", dest="test_db_path", type=str, default=None, help="Path to isolated per-client test SQLite database")
    parser.add_argument("--telemetry_out", "--telemetry-out", dest="telemetry_out", type=str, default=None, help="Output JSON path for per-round convergence & network telemetry")
    parser.add_argument("--model_dir", "--model-dir", dest="model_dir", type=str, default=None, help="Where to save the private trained model (default: <db dir>/models)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--poll_interval", "--poll-interval", dest="poll_interval", type=float, default=1.0, help="Polling interval in seconds")
    parser.add_argument("--poll_timeout", "--poll-timeout", dest="poll_timeout", type=float, default=120.0, help="Polling timeout in seconds")
    return parser.parse_args(args)


def main() -> None:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()
    agent = FederatedClientAgent(
        client_id=args.client_id,
        db_path=args.db_path,
        server_url=args.server_url,
        rounds=args.rounds,
        epochs_per_round=args.epochs_per_round,
        learning_rate=args.lr,
        latent_dim=args.latent_dim,
        sparse_upload=args.sparse_upload,
        dp_clip_norm=args.dp_clip_norm,
        dp_noise_sigma=args.dp_sigma,
        random_state=args.seed,
        poll_interval=args.poll_interval,
        poll_timeout=args.poll_timeout,
        init_scale=args.init_scale,
        use_biases=args.use_biases,
        reg_u=args.reg_u,
        reg_v=args.reg_v,
        reg_bu=args.reg_bu,
        reg_bi=args.reg_bi,
        lambda_anchor=args.lambda_anchor,
        enable_user_community_bias=args.enable_user_community_bias,
        fedprox_mu=args.fedprox_mu,
        lr_decay=args.lr_decay,
        dp_bias_clip_norm=args.dp_bias_clip_norm,
        dp_count_sigma=args.dp_count_sigma,
        test_db_path=args.test_db_path,
        telemetry_out=args.telemetry_out,
        model_dir=args.model_dir,
    )
    agent.run()


if __name__ == "__main__":
    main()
