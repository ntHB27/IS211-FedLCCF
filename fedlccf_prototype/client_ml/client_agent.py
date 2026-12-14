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
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union
import urllib.error
import urllib.parse
import urllib.request

# Ensure workspace root is in sys.path when script is executed directly
_CURRENT_DIR = Path(__file__).resolve().parent
_WORKSPACE_ROOT = _CURRENT_DIR.parent.parent
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

import numpy as np

from fedlccf_prototype.client_ml.local_mf import (
    DEFAULT_LATENT_DIM,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_ITEMS,
    DEFAULT_NUM_USERS,
    MatrixFactorization,
)
from fedlccf_prototype.data.client_data_loader import ClientDataLoader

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
        epochs_per_round: int = 5,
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
        self.dp_noise_sigma = float(dp_noise_sigma)
        self.random_state = random_state
        self.poll_interval = float(poll_interval)
        self.poll_timeout = float(poll_timeout)
        self.http_timeout = float(http_timeout)

        # Persistent HTTP session for connection reuse & transparent GZip decompression
        self._session = requests.Session() if HAS_REQUESTS else None
        if self._session is not None:
            self._session.headers.update({"Accept-Encoding": "gzip, deflate"})

        # Initialize data loader and load partition
        self.loader = ClientDataLoader(self.db_path)
        self.users, self.items, self.ratings = self.loader.get_train_samples()
        self.interaction_counts = self.loader.get_interaction_counts(num_items=self.num_items)
        self.missing_item_ids = self.loader.get_missing_item_ids(num_items=self.num_items)

        # Initialize local Matrix Factorization model with adaptive lambda_k and optional DP
        self.model = MatrixFactorization(
            num_users=self.num_users,
            num_items=self.num_items,
            latent_dim=self.latent_dim,
            learning_rate=self.learning_rate,
            client_id=self.client_id,
            dp_clip_norm=self.dp_clip_norm,
            dp_noise_sigma=self.dp_noise_sigma,
            random_state=self.random_state,
        )
        self.model.set_interaction_counts(self.interaction_counts)

        # Phase 3 state
        self.community_map: Optional[Dict[str, int]] = None
        self.centroids: Optional[Dict[str, List[float]]] = None

        # Telemetry
        self.round_history: List[Dict[str, Any]] = []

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
        if self._session is not None:
            try:
                resp = self._session.post(url, json=data, timeout=self.http_timeout)
                if resp.status_code in (200, 201):
                    try:
                        return resp.status_code, resp.json()
                    except Exception:
                        return resp.status_code, {}
                return resp.status_code, None
            except Exception as e:
                logger.debug("requests POST %s failed: %s", url, e)
                return 0, None

        json_bytes = json.dumps(data).encode("utf-8")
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
            status, payload = self._http_get(endpoint)
            if status == 200 and payload is not None:
                return payload

            if not poll:
                return None

            elapsed = time.time() - start_time
            if elapsed >= self.poll_timeout:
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
        status, _ = self._http_post(endpoint, payload)
        return status in (200, 201)

    # --------------------------------------------------------------------------
    # Federated Execution Loop
    # --------------------------------------------------------------------------

    def run_round(self, round_num: int) -> Dict[str, Any]:
        """Execute a single communication round of the federated protocol."""
        round_start = time.time()

        if round_num == 1:
            r0_data = self.pull_global_factors(0, poll=False)
            if r0_data is not None:
                factors = r0_data.get("global_factors") or r0_data.get("factors")
                if factors is not None:
                    self.model.set_item_factors(np.asarray(factors, dtype=np.float32))
                    logger.info("Client %d initialized with Round 0 global factors", self.client_id)

            self.model.initialize_unobserved_items_mean(interaction_counts=self.interaction_counts)

        if self.community_map is not None and self.centroids is not None:
            self.model.set_community_info(
                community_map=self.community_map,
                centroids=self.centroids,
                activate_anchoring=True,
            )

        t_train_start = time.time()
        losses = self.model.fit(
            users=self.users,
            items=self.items,
            ratings=self.ratings,
            epochs=self.epochs_per_round,
            shuffle=True,
        )
        train_duration = time.time() - t_train_start
        final_loss = losses[-1] if losses else 0.0

        upload_ok = self.upload_factors(round_num=round_num)
        if not upload_ok:
            logger.error("Client %d failed to upload factors for round %d", self.client_id, round_num)

        global_data = self.pull_global_factors(round_num=round_num, poll=True)
        if global_data is not None:
            # Prefer non-compounding training_factors when transitioning across Phase 3 rounds
            next_factors = (
                global_data.get("training_factors")
                or global_data.get("global_factors")
                or global_data.get("factors")
            )
            if next_factors is not None:
                self.model.set_item_factors(np.asarray(next_factors, dtype=np.float32))

            cmap = global_data.get("community_map")
            cents = global_data.get("centroids")
            if cmap is not None and cents is not None:
                self.community_map = cmap
                self.centroids = cents
                logger.info(
                    "Client %d received Leiden community map (%d items, %d centroids)",
                    self.client_id,
                    len(cmap),
                    len(cents),
                )

        total_duration = time.time() - round_start
        round_stats = {
            "client_id": self.client_id,
            "round": round_num,
            "train_loss": float(final_loss),
            "train_duration": float(train_duration),
            "total_duration": float(total_duration),
            "upload_success": bool(upload_ok),
            "has_community_map": bool(self.community_map is not None),
        }
        self.round_history.append(round_stats)
        return round_stats

    def evaluate_local_test(self) -> Optional[Dict[str, float]]:
        """Evaluate this client's trained model against its test partition in test.db."""
        test_db_path = self.db_path.parent / "test.db"
        if not test_db_path.exists():
            return None

        try:
            from fedlccf_prototype.orchestrator.evaluator import Evaluator

            evaluator = Evaluator(test_db_path=test_db_path, data_dir=self.db_path.parent)
            indices = evaluator.client_test_indices.get(self.client_id, np.array([], dtype=np.int64))
            if len(indices) == 0:
                return None

            u_mat = self.model.get_user_factors_for_testing()
            v_mat = self.model.get_item_factors()
            uc_info = self.model.get_user_community_bias_for_testing()
            uc_bias, item_comm = uc_info if uc_info is not None else (None, None)

            preds = evaluator.predict_client_partition(
                client_id=self.client_id,
                user_factors=u_mat,
                item_factors=v_mat,
                fallback_mode="item_or_mean",
                user_community_bias=uc_bias,
                item_comm_idx=item_comm,
            )
            y_true = evaluator.test_ratings[indices]
            rmse, mae = evaluator.compute_metrics(y_true, preds)

            obs_items = list(evaluator.client_observed_items.get(self.client_id, set()))
            cold_mask = ~np.isin(evaluator.test_items[indices], obs_items)
            cold_rmse = evaluator.compute_rmse(y_true[cold_mask], preds[cold_mask]) if np.any(cold_mask) else 0.0

            return {
                "rmse": float(rmse),
                "mae": float(mae),
                "cold_rmse": float(cold_rmse),
                "count": int(len(indices)),
            }
        except Exception as e:
            logger.debug("Client %d skipped test evaluation: %s", self.client_id, e)
            return None

    def run(self) -> List[Dict[str, Any]]:
        """Execute the full federated client workflow for all configured rounds."""
        logger.info(
            "Starting FederatedClientAgent for Client %d (%d ratings, %d rounds, E=%d, sparse=%s, dp_sigma=%.4f)",
            self.client_id,
            len(self.ratings),
            self.rounds,
            self.epochs_per_round,
            self.sparse_upload,
            self.dp_noise_sigma,
        )

        try:
            for r in range(1, self.rounds + 1):
                stats = self.run_round(r)
                logger.info(
                    "Client %d [Round %02d/%02d] Loss=%.4f | Train=%.2fs | Total=%.2fs",
                    self.client_id,
                    r,
                    self.rounds,
                    stats["train_loss"],
                    stats["train_duration"],
                    stats["total_duration"],
                )

            eval_metrics = self.evaluate_local_test()
            if eval_metrics is not None:
                logger.info(
                    "Client %d [FINAL TEST EVAL] RMSE=%.4f | MAE=%.4f | Cold-Start RMSE=%.4f (n=%d ratings)",
                    self.client_id,
                    eval_metrics["rmse"],
                    eval_metrics["mae"],
                    eval_metrics["cold_rmse"],
                    eval_metrics["count"],
                )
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
    parser.add_argument("--epochs_per_round", "--epochs-per-round", dest="epochs_per_round", type=int, default=5, help="Local SGD epochs per round")
    parser.add_argument("--lr", type=float, default=0.01, help="SGD learning rate")
    parser.add_argument("--latent_dim", "--latent-dim", dest="latent_dim", type=int, default=32, help="Latent factor dimension d")
    parser.add_argument("--sparse_upload", "--sparse-upload", dest="sparse_upload", action="store_true", help="Upload only observed item rows")
    parser.add_argument("--dp_sigma", "--dp-sigma", dest="dp_sigma", type=float, default=0.0, help="Differential Privacy Gaussian noise sigma")
    parser.add_argument("--dp_clip_norm", "--dp-clip-norm", dest="dp_clip_norm", type=float, default=None, help="Differential Privacy L2 clipping norm")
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
    )
    agent.run()


if __name__ == "__main__":
    main()
