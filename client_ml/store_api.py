"""
In-store personalized recommendation API for one Fed-LCCF client (cinema).

Runs on the store's own machine next to its private SQLite database and its
private trained model (client_k_model.npz, which contains the user factors U).
Personalized scores r_hat(u, i) = U[u] . V[i] (+ private user-community bias)
are computed HERE, so neither U nor the rating history ever reaches the cloud.

Endpoints:
  GET /health
  GET /store/info                      : store summary (customers, ratings, model status)
  GET /store/users?limit=              : customers of this store (for the web demo picker)
  GET /store/users/{user_id}/history   : what the customer already rated
  GET /store/recommend/{user_id}?k=    : top-k unseen movies for the customer

Usage:
  python -m client_ml.store_api --client-id 1 \\
      --db-path data/client_1.db --port 9001
"""
import argparse
import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Path as FastAPIPath, Query
from fastapi.middleware.cors import CORSMiddleware

from data.movie_catalog import get_catalog

logger = logging.getLogger("fedlccf.store_api")

STORE_SHARES = {1: "45%", 2: "30%", 3: "18%", 4: "7%"}


class StoreModel:
    """Loads a store's private ratings and trained factors and produces recommendations."""

    def __init__(self, client_id: int, db_path: Path, model_path: Path) -> None:
        self.client_id = int(client_id)
        self.db_path = Path(db_path).resolve()
        self.model_path = Path(model_path).resolve()
        self.catalog = get_catalog()

        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT user_id, item_id, rating FROM ratings").fetchall()
        finally:
            conn.close()
        self.history: Dict[int, Dict[int, float]] = {}
        for u, i, r in rows:
            self.history.setdefault(int(u), {})[int(i)] = float(r)
        self.num_ratings = len(rows)

        self.U: Optional[np.ndarray] = None
        self.V: Optional[np.ndarray] = None
        self.global_bias: float = 0.0
        self.user_biases: Optional[np.ndarray] = None
        self.item_biases: Optional[np.ndarray] = None
        self.use_biases: bool = False
        self.uc_bias: Optional[np.ndarray] = None
        self.item_comm: Optional[np.ndarray] = None
        self.rounds = 0
        self.reload()

    def reload(self) -> bool:
        if not self.model_path.exists():
            logger.warning("Model snapshot not found at %s (run the federated client first)", self.model_path)
            return False
        with np.load(self.model_path) as z:
            self.U = z["user_factors"].astype(np.float32)
            self.V = z["item_factors"].astype(np.float32)
            self.global_bias = float(z["global_bias"]) if "global_bias" in z else 0.0
            self.user_biases = z["user_biases"].astype(np.float32) if "user_biases" in z else None
            self.item_biases = z["item_biases"].astype(np.float32) if "item_biases" in z else None
            self.use_biases = bool(z["use_biases"]) if "use_biases" in z else (self.user_biases is not None and self.item_biases is not None)
            uc = z["user_community_bias"]
            ic = z["item_comm_idx"]
            self.uc_bias = uc.astype(np.float32) if uc.size else None
            self.item_comm = ic.astype(np.int32) if ic.size else None
            self.rounds = int(z["rounds"])
        logger.info("Store %d loaded model (%d rounds) from %s", self.client_id, self.rounds, self.model_path)
        return True

    @property
    def trained(self) -> bool:
        return self.U is not None and self.V is not None

    def score_all(self, user_id: int) -> np.ndarray:
        assert self.U is not None and self.V is not None
        scores = self.V @ self.U[user_id]
        if self.use_biases and self.user_biases is not None and self.item_biases is not None:
            scores = scores + np.float32(self.global_bias) + self.user_biases[user_id] + self.item_biases
        if self.uc_bias is not None and self.item_comm is not None:
            valid = self.item_comm >= 0
            scores[valid] += self.uc_bias[user_id, self.item_comm[valid]]
        return np.clip(scores, 1.0, 5.0)


def create_store_app(store: StoreModel) -> FastAPI:
    app = FastAPI(
        title=f"Fed-LCCF Store API — Rạp {store.client_id}",
        description="Gợi ý cá nhân hóa tính tại rạp. Ma trận U và lịch sử đánh giá không rời khỏi máy này.",
        version="1.0.0",
    )
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])
    catalog = store.catalog

    def require_user(user_id: int) -> None:
        if user_id not in store.history:
            raise HTTPException(status_code=404, detail=f"Khách {user_id} không thuộc rạp {store.client_id}")

    def require_model() -> None:
        if not store.trained and not store.reload():
            raise HTTPException(
                status_code=503,
                detail="Rạp chưa có model. Hãy chạy client_agent để huấn luyện federated trước.",
            )

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {"status": "healthy", "client_id": store.client_id, "trained": store.trained}

    @app.get("/store/info")
    async def info() -> Dict[str, Any]:
        return {
            "client_id": store.client_id,
            "name": f"Rạp {store.client_id}",
            "data_share": STORE_SHARES.get(store.client_id),
            "num_customers": len(store.history),
            "num_ratings": store.num_ratings,
            "trained": store.trained,
            "rounds": store.rounds,
            "privacy": "U và lịch sử đánh giá được giữ tại rạp; chỉ V được gửi lên cloud.",
        }

    @app.get("/store/users")
    async def users(limit: int = Query(60, ge=1, le=1000)) -> Dict[str, Any]:
        ranked = sorted(store.history.items(), key=lambda kv: -len(kv[1]))[:limit]
        return {
            "client_id": store.client_id,
            "users": [{"user_id": u, "num_ratings": len(h)} for u, h in ranked],
        }

    @app.get("/store/users/{user_id}/history")
    async def history(
        user_id: int = FastAPIPath(..., ge=0),
        limit: int = Query(12, ge=1, le=100),
    ) -> Dict[str, Any]:
        require_user(user_id)
        items = sorted(store.history[user_id].items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        return {
            "user_id": user_id,
            "total": len(store.history[user_id]),
            "results": [{**catalog.get(i), "rating": r} for i, r in items],
        }

    @app.get("/store/recommend/{user_id}")
    async def recommend(
        user_id: int = FastAPIPath(..., ge=0),
        k: int = Query(12, ge=1, le=50),
        genre: Optional[str] = Query(None, description="Lọc theo thể loại"),
    ) -> Dict[str, Any]:
        require_user(user_id)
        require_model()
        scores = store.score_all(user_id)
        seen = np.fromiter(store.history[user_id].keys(), dtype=np.int64)
        scores[seen] = -np.inf
        results: List[Dict[str, Any]] = []
        for i in np.argsort(-scores):
            if not np.isfinite(scores[i]):
                break
            meta = catalog.get(int(i))
            if genre and genre not in meta["genres"]:
                continue
            meta["predicted_rating"] = round(float(scores[i]), 2)
            if store.item_comm is not None:
                meta["community"] = int(store.item_comm[i])
            results.append(meta)
            if len(results) >= k:
                break
        return {
            "client_id": store.client_id,
            "user_id": user_id,
            "computed_at": f"Rạp {store.client_id} (on-premise)",
            "results": results,
        }

    return app


def parse_args(args=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fed-LCCF in-store recommendation API")
    parser.add_argument("--client_id", "--client-id", dest="client_id", type=int, required=True)
    parser.add_argument("--db_path", "--db-path", dest="db_path", type=str, required=True)
    parser.add_argument("--model_path", "--model-path", dest="model_path", type=str, default=None,
                        help="Default: <db dir>/models/client_<id>_model.npz")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None, help="Default: 9000 + client_id")
    return parser.parse_args(args)


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()
    db_path = Path(args.db_path)
    model_path = Path(args.model_path) if args.model_path else db_path.resolve().parent / "models" / f"client_{args.client_id}_model.npz"
    store = StoreModel(args.client_id, db_path, model_path)
    port = args.port or 9000 + args.client_id
    uvicorn.run(create_store_app(store), host=args.host, port=port)


if __name__ == "__main__":
    main()
