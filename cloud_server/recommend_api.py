"""
Public recommendation API for the Fed-LCCF Central Server.

The Central Server only ever sees the global item factor matrix V, the Leiden
community map and aggregated per-item interaction counts. It never holds user
factors U, so it can only serve *non-personalized* recommendations:

  GET /api/v1/model/info                      : model status (round, phase, communities)
  GET /api/v1/model/items?q=                  : movie title search
  GET /api/v1/model/items/{item_id}           : movie detail + community
  GET /api/v1/model/items/{item_id}/similar   : item-to-item similarity on V (cosine)
  GET /api/v1/model/communities               : Leiden movie communities
  GET /api/v1/model/popular                   : cold-start picks for brand-new users

Personalized "for you" recommendations are computed inside each store by
client_ml/store_api.py, where the private U matrix lives.

The latest global model is also persisted to data/models/global_model.npz after
every aggregation, so these endpoints keep working after a server restart.
"""
import logging
import os
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from fastapi import APIRouter, HTTPException, Path as FastAPIPath, Query

from data.movie_catalog import DEFAULT_MODEL_DIR, get_catalog

logger = logging.getLogger("fedlccf.recommend")

GLOBAL_SNAPSHOT_NAME = "global_model.npz"


def _model_dir() -> Path:
    return Path(os.environ.get("FEDLCCF_MODEL_DIR", str(DEFAULT_MODEL_DIR)))


class GlobalModelView:
    """Read-only view of the latest global model (live aggregator or saved snapshot)."""

    def __init__(self, aggregator: Any) -> None:
        self.aggregator = aggregator
        self._lock = threading.Lock()
        self._snapshot: Optional[Dict[str, Any]] = None
        self._cache_key: Optional[Tuple[str, int]] = None
        self._normed: Optional[np.ndarray] = None
        self._load_snapshot()

    # ------------------------------------------------------------------ persistence
    def _load_snapshot(self) -> None:
        path = _model_dir() / GLOBAL_SNAPSHOT_NAME
        if not path.exists():
            return
        try:
            with np.load(path) as z:
                comm = z["community_ids"]
                self._snapshot = {
                    "round": int(z["round"]),
                    "phase": int(z["phase"]),
                    "factors": z["factors"].astype(np.float32),
                    "popularity": z["popularity"].astype(np.float32),
                    "community_map": {i: int(c) for i, c in enumerate(comm)} if comm.size else None,
                    "modularity": float(z["modularity"]) if "modularity" in z else None,
                }
            logger.info("Loaded global model snapshot (round %d) from %s", self._snapshot["round"], path)
        except Exception as exc:  # pragma: no cover - corrupt snapshot should not crash server
            logger.warning("Could not load global snapshot %s: %s", path, exc)

    def save_snapshot(self) -> None:
        """Persist the current aggregator state (only public data: V, communities, counts)."""
        agg = self.aggregator
        if agg.current_round <= 0:
            return
        cmap = agg.community_map
        comm = (
            np.array([cmap.get(i, -1) for i in range(agg.num_items)], dtype=np.int32)
            if cmap
            else np.array([], dtype=np.int32)
        )
        meta = agg.clustering_metadata or {}
        out_dir = _model_dir()
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp = out_dir / (GLOBAL_SNAPSHOT_NAME + ".tmp.npz")
            np.savez_compressed(
                tmp,
                round=np.int32(agg.current_round),
                phase=np.int32(agg.current_phase),
                factors=agg.get_global_factors(),
                popularity=agg.item_popularity,
                community_ids=comm,
                modularity=np.float32(meta.get("modularity", np.nan)),
            )
            tmp.replace(out_dir / GLOBAL_SNAPSHOT_NAME)
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not save global snapshot: %s", exc)

    # ------------------------------------------------------------------ state access
    def state(self) -> Optional[Dict[str, Any]]:
        """Return the freshest model state, preferring the live aggregator."""
        agg = self.aggregator
        if agg.current_round > 0:
            meta = agg.clustering_metadata or {}
            return {
                "source": "live",
                "round": agg.current_round,
                "phase": agg.current_phase,
                "factors": agg.get_global_factors(),
                "popularity": agg.item_popularity,
                "community_map": agg.community_map,
                "modularity": meta.get("modularity"),
            }
        if self._snapshot is not None:
            return {"source": "snapshot", **self._snapshot}
        return None

    def require_state(self) -> Dict[str, Any]:
        st = self.state()
        if st is None:
            raise HTTPException(
                status_code=503,
                detail="Model chưa được huấn luyện. Hãy chạy các client federated trước.",
            )
        return st

    def normalized_factors(self, st: Dict[str, Any]) -> np.ndarray:
        """Row-normalized, mean-centered V for cosine similarity (cached per round)."""
        key = (st["source"], int(st["round"]))
        with self._lock:
            if self._cache_key != key or self._normed is None:
                V = st["factors"].astype(np.float32)
                V = V - V.mean(axis=0, keepdims=True)
                norms = np.linalg.norm(V, axis=1, keepdims=True)
                self._normed = V / np.maximum(norms, 1e-8)
                self._cache_key = key
            return self._normed


def create_recommend_router(aggregator: Any) -> Tuple[APIRouter, GlobalModelView]:
    """Build the public recommendation router bound to the server's aggregator."""
    router = APIRouter(prefix="/api/v1/model", tags=["Recommendation"])
    view = GlobalModelView(aggregator)
    catalog = get_catalog()

    def enrich(item_id: int, st: Optional[Dict[str, Any]], **extra: Any) -> Dict[str, Any]:
        meta = catalog.get(item_id)
        if st is not None:
            cmap = st.get("community_map")
            meta["community"] = int(cmap.get(item_id, -1)) if cmap else None
            meta["popularity"] = int(st["popularity"][item_id])
        meta.update(extra)
        return meta

    def check_item(item_id: int) -> None:
        if item_id < 0 or item_id >= aggregator.num_items:
            raise HTTPException(status_code=404, detail=f"item_id {item_id} không tồn tại")

    @router.get("/info")
    async def model_info() -> Dict[str, Any]:
        """Model status: which round the global model comes from, phase and communities."""
        st = view.state()
        if st is None:
            return {"trained": False, "num_items": len(catalog)}
        cmap = st.get("community_map")
        return {
            "trained": True,
            "source": st["source"],
            "round": int(st["round"]),
            "phase": int(st["phase"]),
            "num_items": int(st["factors"].shape[0]),
            "latent_dim": int(st["factors"].shape[1]),
            "num_communities": len(set(cmap.values())) if cmap else 0,
            "modularity": None if st.get("modularity") is None or np.isnan(st["modularity"]) else round(float(st["modularity"]), 4),
            "observed_items": int(np.sum(st["popularity"] > 0)),
        }

    @router.get("/items")
    async def search_items(
        q: str = Query("", description="Từ khóa tên phim"),
        limit: int = Query(10, ge=1, le=50),
    ) -> Dict[str, Any]:
        """Search movies by title."""
        st = view.state()
        results = [enrich(m["item_id"], st) for m in catalog.search(q, limit=limit)]
        return {"query": q, "results": results}

    @router.get("/items/{item_id}")
    async def item_detail(item_id: int = FastAPIPath(..., ge=0)) -> Dict[str, Any]:
        check_item(item_id)
        return enrich(item_id, view.state())

    @router.get("/items/{item_id}/similar")
    async def similar_items(
        item_id: int = FastAPIPath(..., ge=0),
        k: int = Query(12, ge=1, le=50),
        min_popularity: int = Query(3, ge=0, description="Bỏ qua phim quá ít lượt xem (nhiễu)"),
    ) -> Dict[str, Any]:
        """Movies whose global item factors are closest (cosine) to the given movie."""
        check_item(item_id)
        st = view.require_state()
        Vn = view.normalized_factors(st)
        sims = Vn @ Vn[item_id]
        sims[item_id] = -np.inf
        sims[st["popularity"] < min_popularity] = -np.inf
        top = np.argsort(-sims)[:k]
        return {
            "item": enrich(item_id, st),
            "round": int(st["round"]),
            "results": [enrich(int(i), st, similarity=round(float(sims[i]), 4)) for i in top if np.isfinite(sims[i])],
        }

    @router.get("/communities")
    async def communities(top: int = Query(8, ge=1, le=30)) -> Dict[str, Any]:
        """Leiden communities with size, dominant genres and most-watched member movies."""
        st = view.require_state()
        cmap = st.get("community_map")
        if not cmap:
            raise HTTPException(status_code=409, detail="Chưa có phân cụm Leiden (cần chạy tới round 5).")
        pop = st["popularity"]
        members: Dict[int, List[int]] = {}
        for item, comm in cmap.items():
            members.setdefault(int(comm), []).append(int(item))
        out = []
        for comm_id in sorted(members):
            items = members[comm_id]
            genre_counter: Counter = Counter()
            for i in items:
                genre_counter.update(catalog.get(i)["genres"])
            ranked = sorted(items, key=lambda i: -pop[i])[:top]
            out.append(
                {
                    "community": comm_id,
                    "size": len(items),
                    "total_interactions": int(sum(pop[i] for i in items)),
                    "top_genres": [{"genre": g, "count": c} for g, c in genre_counter.most_common(5)],
                    "items": [enrich(i, st) for i in ranked],
                }
            )
        out.sort(key=lambda c: -c["size"])
        return {"round": int(st["round"]), "modularity": st.get("modularity"), "communities": out}

    @router.get("/popular")
    async def popular(
        k: int = Query(12, ge=1, le=50),
        diverse: bool = Query(True, description="Lấy luân phiên giữa các cụm Leiden để đa dạng"),
    ) -> Dict[str, Any]:
        """Cold-start picks for a brand-new user with no history (no U needed)."""
        st = view.require_state()
        pop = st["popularity"]
        order = [int(i) for i in np.argsort(-pop) if pop[i] > 0]
        cmap = st.get("community_map")
        picks: List[int] = []
        if diverse and cmap:
            buckets: Dict[int, List[int]] = {}
            for i in order:
                buckets.setdefault(cmap.get(i, -1), []).append(i)
            queues = sorted(buckets.values(), key=lambda b: -pop[b[0]])
            while len(picks) < k and any(queues):
                for q in queues:
                    if q and len(picks) < k:
                        picks.append(q.pop(0))
        else:
            picks = order[:k]
        return {"round": int(st["round"]), "diverse": diverse, "results": [enrich(i, st) for i in picks]}

    return router, view
