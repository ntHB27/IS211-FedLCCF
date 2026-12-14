"""
FastAPI Central Aggregation Server for Fed-LCCF.

Exposes REST API endpoints coordinating the 20-round Federated Learning protocol:
1. GET  /health                                 : Server liveness probe and state.
2. POST /api/v1/fl/upload_factors              : Dense or sparse client factors upload.
3. GET  /api/v1/fl/get_global_factors/{round}  : Global factor retrieval (GZip compressed).
4. GET  /api/v1/fl/round_status                : Round barrier inspection and synchronization state.
"""

import argparse
import asyncio
import logging
import os
import sys
import time
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, HTTPException, Path as FastAPIPath, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from cloud_server.aggregator import (
    DEFAULT_GAMMA,
    DEFAULT_GAMMA_DECAY,
    DEFAULT_INIT_SCALE,
    DEFAULT_LATENT_DIM,
    DEFAULT_NUM_ITEMS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_SERVER_MOMENTUM,
    DEFAULT_SERVER_OPTIMIZER,
    FORBIDDEN_PRIVATE_KEYS,
    FederatedAggregator,
    SUPPORTED_SERVER_OPTIMIZERS,
)
from cloud_server.barrier import (
    DEFAULT_EXPECTED_CLIENTS,
    RoundBarrierManager,
)
from cloud_server.leiden_engine import (
    DEFAULT_LEIDEN_ITERATIONS,
    DEFAULT_LEIDEN_OBJECTIVE,
    SUPPORTED_LEIDEN_OBJECTIVES,
)
from cloud_server.recommend_api import create_recommend_router

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")

logger = logging.getLogger("fedlccf.server")


# ------------------------------------------------------------------------------
# Request & Response Schemas
# ------------------------------------------------------------------------------

class FactorUploadRequest(BaseModel):
    """Client factor and interaction count upload payload schema (dense or sparse)."""

    client_id: int = Field(..., description="Client ID (1..4)", ge=1)
    round: int = Field(..., description="Federated communication round index (1..20)", ge=1)
    is_sparse: bool = Field(False, description="Whether payload encodes only observed item rows")
    num_items: Optional[int] = Field(None, description="Total item catalog size when sparse")
    observed_indices: Optional[List[int]] = Field(None, description="0-based observed item IDs when sparse")
    sparse_item_factors: Optional[List[List[float]]] = Field(None, description="Observed item factors (|I_obs| x d)")
    sparse_item_biases: Optional[List[float]] = Field(None, description="Observed item biases (|I_obs|)")
    sparse_item_counts: Optional[List[int]] = Field(None, description="Observed item counts (|I_obs|)")
    item_factors: Optional[List[List[float]]] = Field(None, description="Item factor matrix (1682 x 32)")
    item_biases: Optional[List[float]] = Field(None, description="Item bias vector (length 1682)")
    factors: Optional[List[List[float]]] = Field(None, description="Legacy alias for item_factors")
    item_counts: Optional[List[int]] = Field(None, description="Item interaction frequency vector (length 1682)")
    counts: Optional[List[int]] = Field(None, description="Legacy alias for item_counts")
    num_samples: Optional[int] = Field(0, description="Total local ratings count")
    local_loss: Optional[float] = Field(0.0, description="Training loss after local epoch")

    @model_validator(mode="before")
    @classmethod
    def reject_private_user_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            forbidden = set(data.keys()) & FORBIDDEN_PRIVATE_KEYS
            if forbidden:
                raise ValueError(
                    f"Privacy violation: user-level private field(s) {sorted(forbidden)} are forbidden."
                )
        return data

    @model_validator(mode="after")
    def validate_factors_and_counts(self) -> "FactorUploadRequest":
        # Sparse mode validation
        if self.is_sparse or (self.observed_indices is not None and self.sparse_item_factors is not None):
            if (
                self.observed_indices is None
                or self.sparse_item_factors is None
                or self.sparse_item_counts is None
            ):
                raise ValueError(
                    "Sparse upload requires 'observed_indices', 'sparse_item_factors', and 'sparse_item_counts'."
                )
            if (
                self.sparse_item_biases is not None
                and len(self.sparse_item_biases) != len(self.observed_indices)
            ):
                raise ValueError(
                    "Sparse upload 'sparse_item_biases' length must match 'observed_indices'."
                )
            self.is_sparse = True
            return self

        # Dense mode validation with alias resolution
        if self.item_factors is None and self.factors is None:
            raise ValueError("Either 'item_factors' (or 'factors') or sparse payload fields must be provided.")
        if self.item_factors is None:
            self.item_factors = self.factors

        if self.item_counts is None and self.counts is None:
            raise ValueError("Either 'item_counts' or 'counts' must be provided.")
        if self.item_counts is None:
            self.item_counts = self.counts

        return self


class FactorUploadResponse(BaseModel):
    """Response returned upon receiving a client upload."""

    status: str = "accepted"
    client_id: int
    round: int
    uploaded_count: int
    barrier_reached: bool


class GlobalFactorsResponse(BaseModel):
    """Global aggregated factors, biases, and community partition response."""

    round: int
    phase: int
    global_factors: List[List[float]]
    factors: Optional[List[List[float]]] = None
    training_factors: Optional[List[List[float]]] = None
    global_biases: Optional[List[float]] = None
    training_biases: Optional[List[float]] = None
    community_map: Optional[Dict[str, int]] = None
    centroids: Optional[Dict[str, List[float]]] = None
    bias_centroids: Optional[Dict[str, float]] = None
    num_communities: Optional[int] = None
    leiden_objective: Optional[str] = None
    leiden_resolution: Optional[float] = None


class RoundStatusResponse(BaseModel):
    """Synchronization barrier status response."""

    current_round: int
    round: int
    expected_clients: int
    uploaded_clients: List[int]
    uploaded_count: int
    round_completed: bool
    phase: int


class HealthResponse(BaseModel):
    """Server health probe and diagnostic status."""

    status: str
    current_round: int
    phase: int
    total_clients_registered: int
    uptime_seconds: float


# ------------------------------------------------------------------------------
# Application Factory
# ------------------------------------------------------------------------------

def _parse_recluster_rounds(raw_val: Any) -> Optional[List[int]]:
    """Parse re-clustering round indices from None, CSV string, or list of strings/ints."""
    if raw_val is None:
        return None
    if isinstance(raw_val, str):
        tokens = [t.strip() for t in raw_val.replace(" ", ",").split(",") if t.strip()]
        return [int(t) for t in tokens] if tokens else None
    if isinstance(raw_val, (list, tuple)):
        out: List[int] = []
        for item in raw_val:
            if isinstance(item, str):
                out.extend(int(t.strip()) for t in item.replace(" ", ",").split(",") if t.strip())
            else:
                out.append(int(item))
        return out if out else None
    return [int(raw_val)]


def create_app(
    expected_clients: Optional[int] = None,
    num_items: int = DEFAULT_NUM_ITEMS,
    latent_dim: int = DEFAULT_LATENT_DIM,
    gamma: Optional[float] = None,
    seed: Optional[int] = None,
    init_scale: Optional[float] = None,
    gamma_decay: Optional[float] = None,
    bias_gamma: Optional[float] = None,
    leiden_objective: Optional[str] = None,
    leiden_resolution: Optional[float] = None,
    leiden_iterations: Optional[int] = None,
    recluster_interval: Optional[int] = None,
    recluster_rounds: Optional[List[int]] = None,
    total_rounds: Optional[int] = None,
    server_optimizer: Optional[str] = None,
    server_lr: Optional[float] = None,
    server_momentum: Optional[float] = None,
) -> FastAPI:
    """Construct and configure the Fed-LCCF FastAPI central server."""
    if expected_clients is None:
        expected_clients = int(os.environ.get("EXPECTED_CLIENTS", DEFAULT_EXPECTED_CLIENTS))
    if gamma is None:
        gamma = float(os.environ.get("GAMMA", DEFAULT_GAMMA))
    if seed is None:
        seed = int(os.environ.get("SEED", DEFAULT_RANDOM_SEED))
    if init_scale is None:
        env_init = os.environ.get("INIT_SCALE")
        init_scale = float(env_init) if env_init else DEFAULT_INIT_SCALE
    if gamma_decay is None:
        env_decay = os.environ.get("GAMMA_DECAY")
        gamma_decay = float(env_decay) if env_decay else DEFAULT_GAMMA_DECAY
    if bias_gamma is None and os.environ.get("BIAS_GAMMA"):
        bias_gamma = float(os.environ["BIAS_GAMMA"])
    if leiden_objective is None:
        leiden_objective = os.environ.get("LEIDEN_OBJECTIVE", DEFAULT_LEIDEN_OBJECTIVE)
    if leiden_resolution is None and os.environ.get("LEIDEN_RESOLUTION"):
        leiden_resolution = float(os.environ["LEIDEN_RESOLUTION"])
    if leiden_iterations is None:
        env_iter = os.environ.get("LEIDEN_ITERATIONS")
        leiden_iterations = int(env_iter) if env_iter else DEFAULT_LEIDEN_ITERATIONS
    if recluster_interval is None and os.environ.get("RECLUSTER_INTERVAL"):
        recluster_interval = int(os.environ["RECLUSTER_INTERVAL"])
    if recluster_rounds is None and os.environ.get("RECLUSTER_ROUNDS"):
        recluster_rounds = _parse_recluster_rounds(os.environ["RECLUSTER_ROUNDS"])
    else:
        recluster_rounds = _parse_recluster_rounds(recluster_rounds)
    if total_rounds is None and os.environ.get("TOTAL_ROUNDS"):
        total_rounds = int(os.environ["TOTAL_ROUNDS"])
    if server_optimizer is None:
        server_optimizer = os.environ.get("SERVER_OPTIMIZER", DEFAULT_SERVER_OPTIMIZER)
    if server_lr is None and os.environ.get("SERVER_LR"):
        server_lr = float(os.environ["SERVER_LR"])
    if server_momentum is None:
        env_mom = os.environ.get("SERVER_MOMENTUM")
        server_momentum = float(env_mom) if env_mom else DEFAULT_SERVER_MOMENTUM

    app = FastAPI(
        title="Fed-LCCF Central Aggregation Server",
        description="Federated Leiden Community Collaborative Filtering Cloud Server",
        version="1.1.0",
    )

    app.add_middleware(GZipMiddleware, minimum_size=1000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    barrier = RoundBarrierManager(expected_clients=expected_clients)
    aggregator = FederatedAggregator(
        num_items=num_items,
        latent_dim=latent_dim,
        gamma=gamma,
        gamma_decay=gamma_decay,
        random_state=seed,
        init_scale=init_scale,
        bias_gamma=bias_gamma,
        leiden_objective=leiden_objective,
        leiden_resolution=leiden_resolution,
        leiden_iterations=leiden_iterations,
        recluster_rounds=recluster_rounds,
        recluster_interval=recluster_interval,
        total_rounds=total_rounds,
        server_optimizer=server_optimizer,
        server_lr=server_lr,
        server_momentum=server_momentum,
    )
    start_time = time.time()

    app.state.barrier = barrier
    app.state.aggregator = aggregator
    app.state.start_time = start_time

    recommend_router, model_view = create_recommend_router(aggregator)
    app.router.routes.extend(recommend_router.routes)
    app.state.model_view = model_view

    if os.path.isdir(WEB_DIR):
        app.mount("/web", StaticFiles(directory=WEB_DIR, html=True), name="web")

        @app.get("/", include_in_schema=False)
        async def root_redirect() -> RedirectResponse:
            return RedirectResponse(url="/web/")

    # --------------------------------------------------------------------------
    # 1. Health Probe Endpoint
    # --------------------------------------------------------------------------
    @app.get("/health", response_model=HealthResponse, tags=["Diagnostics"])
    async def health_check() -> HealthResponse:
        """Liveness probe reporting current federated round, phase, and uptime."""
        uptime = round(time.time() - start_time, 2)
        cur_round = barrier.current_round
        cur_phase = aggregator.current_phase
        return HealthResponse(
            status="healthy",
            current_round=cur_round,
            phase=cur_phase,
            total_clients_registered=expected_clients,
            uptime_seconds=uptime,
        )

    # --------------------------------------------------------------------------
    # 2. Factor Upload Endpoint
    # --------------------------------------------------------------------------
    @app.post(
        "/api/v1/fl/upload_factors",
        response_model=FactorUploadResponse,
        status_code=status.HTTP_200_OK,
        tags=["Federated Learning"],
    )
    async def upload_factors(
        payload: FactorUploadRequest = Body(...),
    ) -> FactorUploadResponse:
        """Receive dense or sparse item factor updates from a participating client."""
        client_id = payload.client_id
        round_num = payload.round

        is_complete, uploaded_count, _ = barrier.register_upload(
            client_id=client_id,
            round_num=round_num,
            payload=payload,
        )

        if is_complete and not aggregator.has_round(round_num):
            uploads = barrier.get_uploads(round_num)
            logger.info("Executing server aggregation for round %d...", round_num)
            aggregator.aggregate_round(round_num=round_num, client_uploads=uploads)
            barrier.mark_round_completed(round_num)
            barrier.set_current_round(round_num + 1)
            model_view.save_snapshot()

        return FactorUploadResponse(
            status="accepted",
            client_id=client_id,
            round=round_num,
            uploaded_count=uploaded_count,
            barrier_reached=is_complete,
        )

    # --------------------------------------------------------------------------
    # 3. Global Factor Retrieval Endpoint
    # --------------------------------------------------------------------------
    @app.get(
        "/api/v1/fl/get_global_factors/{round}",
        response_model=GlobalFactorsResponse,
        response_model_exclude_none=True,
        tags=["Federated Learning"],
    )
    async def get_global_factors(
        round: int = FastAPIPath(..., ge=0, description="Target round number (0 for initial seed)"),
        timeout: float = Query(30.0, ge=0.0, le=180.0, description="Max seconds to await barrier completion"),
        poll: bool = Query(False, description="If True, return immediately (202 if not ready) without waiting"),
    ) -> Any:
        """Retrieve global item factors for a given communication round."""
        if round == 0:
            payload = aggregator.get_factors_payload_dict(0)
            if payload is not None:
                return payload
            raise HTTPException(status_code=500, detail="Round 0 factors not initialized")

        if aggregator.has_round(round):
            if round >= 5 and (aggregator.community_map is None or aggregator.centroids is None):
                if poll or timeout <= 0:
                    return JSONResponse(
                        status_code=status.HTTP_202_ACCEPTED,
                        content={
                            "status": "waiting",
                            "round": round,
                            "message": "Phase 2 Leiden clustering in progress.",
                        },
                    )
            else:
                payload = aggregator.get_factors_payload_dict(round)
                if payload is not None:
                    return payload

        if poll or timeout <= 0:
            return JSONResponse(
                status_code=status.HTTP_202_ACCEPTED,
                content={
                    "status": "waiting",
                    "round": round,
                    "message": f"Round {round} aggregation is pending client uploads.",
                },
            )

        ready = await barrier.wait_for_round(round, timeout=timeout)
        if ready:
            poll_start = time.monotonic()
            while not aggregator.has_round(round) or (round >= 5 and (aggregator.community_map is None or aggregator.centroids is None)):
                if (time.monotonic() - poll_start) >= timeout:
                    break
                await asyncio.sleep(0.02)

            if aggregator.has_round(round) and (round < 5 or (aggregator.community_map is not None and aggregator.centroids is not None)):
                payload = aggregator.get_factors_payload_dict(round)
                if payload is not None:
                    return payload

        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content={
                "status": "waiting",
                "round": round,
                "message": f"Round {round} still awaiting uploads; polling suggested.",
            },
        )

    # --------------------------------------------------------------------------
    # 4. Round Status Endpoint
    # --------------------------------------------------------------------------
    @app.get(
        "/api/v1/fl/round_status",
        response_model=RoundStatusResponse,
        tags=["Federated Learning"],
    )
    async def get_round_status(
        round: Optional[int] = Query(None, ge=1, description="Round to inspect (defaults to current active round)"),
    ) -> RoundStatusResponse:
        """Inspect barrier progress, uploaded client IDs, and phase for a round."""
        target_round = barrier.current_round if round is None else round
        status_info = barrier.get_round_status(target_round)
        phase = aggregator.get_phase_for_round(target_round)

        return RoundStatusResponse(
            current_round=status_info["current_round"],
            round=status_info["round"],
            expected_clients=status_info["expected_clients"],
            uploaded_clients=status_info["uploaded_clients"],
            uploaded_count=status_info["uploaded_count"],
            round_completed=status_info["round_completed"],
            phase=phase,
        )

    return app


# Default singleton application instance
app = create_app()


# ------------------------------------------------------------------------------
# CLI Entrypoint for Direct Server Execution
# ------------------------------------------------------------------------------

def parse_args(args=None) -> argparse.Namespace:
    """Parse CLI arguments for server execution."""
    parser = argparse.ArgumentParser(description="Fed-LCCF Central Aggregation Server")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host interface (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind (default: 8000)")
    parser.add_argument("--clients", type=int, default=DEFAULT_EXPECTED_CLIENTS, help="Expected clients (default: 4)")
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED, help="Random seed (default: 42)")
    parser.add_argument(
        "--init-scale", "--init_scale", dest="init_scale",
        type=float, default=DEFAULT_INIT_SCALE,
        help="Gaussian std for Round 0 seed factors (default: 0.01)",
    )
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA, help="Shrinkage gamma (default: 10.0)")
    parser.add_argument(
        "--gamma-decay", "--gamma_decay", dest="gamma_decay",
        type=float, default=DEFAULT_GAMMA_DECAY,
        help="Per-round shrinkage decay factor in Phase 3 (default: 0.88)",
    )
    parser.add_argument(
        "--bias-gamma", "--bias_gamma", dest="bias_gamma",
        type=float, default=None,
        help="Shrinkage gamma for item biases (defaults to --gamma)",
    )
    parser.add_argument(
        "--leiden-objective", "--leiden_objective", dest="leiden_objective",
        type=str, default=DEFAULT_LEIDEN_OBJECTIVE, choices=list(SUPPORTED_LEIDEN_OBJECTIVES),
        help="Leiden partition objective (default: modularity)",
    )
    parser.add_argument(
        "--leiden-resolution", "--leiden_resolution", dest="leiden_resolution",
        type=float, default=None,
        help="Leiden resolution parameter (defaults by objective)",
    )
    parser.add_argument(
        "--leiden-iterations", "--leiden_iterations", dest="leiden_iterations",
        type=int, default=DEFAULT_LEIDEN_ITERATIONS,
        help="Leiden refinement iterations (default: 2)",
    )
    parser.add_argument(
        "--recluster-interval", "--recluster_interval", dest="recluster_interval",
        type=int, default=None,
        help="Re-cluster every N rounds after Round 5 (default: None)",
    )
    parser.add_argument(
        "--recluster-rounds", "--recluster_rounds", dest="recluster_rounds",
        nargs="+", default=None,
        help="Explicit rounds for dynamic Leiden re-clustering (e.g. 5 10 15 or 5,10,15)",
    )
    parser.add_argument(
        "--server-optimizer", "--server_optimizer", dest="server_optimizer",
        type=str, default=DEFAULT_SERVER_OPTIMIZER, choices=list(SUPPORTED_SERVER_OPTIMIZERS),
        help="Server-side optimizer (default: fedavg)",
    )
    parser.add_argument(
        "--server-lr", "--server_lr", dest="server_lr",
        type=float, default=None,
        help="Server learning rate (defaults: 1.0 for fedavg/fedavgm, 0.02 for fedadam)",
    )
    parser.add_argument(
        "--server-momentum", "--server_momentum", dest="server_momentum",
        type=float, default=DEFAULT_SERVER_MOMENTUM,
        help="Server momentum for fedavgm (default: 0.9)",
    )
    parser.add_argument(
        "--total-rounds", "--total_rounds", dest="total_rounds",
        type=int, default=None,
        help="Total training rounds (skips re-clustering on final round when set)",
    )
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn auto-reload")
    return parser.parse_args(args)


def main() -> None:
    """CLI execution entrypoint using uvicorn."""
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()
    logger.info("Starting Fed-LCCF Central Aggregation Server on %s:%d...", args.host, args.port)

    recluster_rounds = _parse_recluster_rounds(args.recluster_rounds)

    os.environ["EXPECTED_CLIENTS"] = str(args.clients)
    os.environ["GAMMA"] = str(args.gamma)
    os.environ["SEED"] = str(args.seed)
    os.environ["INIT_SCALE"] = str(args.init_scale)
    os.environ["GAMMA_DECAY"] = str(args.gamma_decay)
    os.environ["LEIDEN_OBJECTIVE"] = str(args.leiden_objective)
    os.environ["LEIDEN_ITERATIONS"] = str(args.leiden_iterations)
    os.environ["SERVER_OPTIMIZER"] = str(args.server_optimizer)
    os.environ["SERVER_MOMENTUM"] = str(args.server_momentum)
    if args.bias_gamma is not None:
        os.environ["BIAS_GAMMA"] = str(args.bias_gamma)
    if args.leiden_resolution is not None:
        os.environ["LEIDEN_RESOLUTION"] = str(args.leiden_resolution)
    if args.recluster_interval is not None:
        os.environ["RECLUSTER_INTERVAL"] = str(args.recluster_interval)
    if recluster_rounds is not None:
        os.environ["RECLUSTER_ROUNDS"] = ",".join(str(r) for r in recluster_rounds)
    if args.server_lr is not None:
        os.environ["SERVER_LR"] = str(args.server_lr)
    if args.total_rounds is not None:
        os.environ["TOTAL_ROUNDS"] = str(args.total_rounds)

    global app
    app = create_app(
        expected_clients=args.clients,
        gamma=args.gamma,
        seed=args.seed,
        init_scale=args.init_scale,
        gamma_decay=args.gamma_decay,
        bias_gamma=args.bias_gamma,
        leiden_objective=args.leiden_objective,
        leiden_resolution=args.leiden_resolution,
        leiden_iterations=args.leiden_iterations,
        recluster_interval=args.recluster_interval,
        recluster_rounds=recluster_rounds,
        total_rounds=args.total_rounds,
        server_optimizer=args.server_optimizer,
        server_lr=args.server_lr,
        server_momentum=args.server_momentum,
    )
    if "cloud_server.server" in sys.modules:
        sys.modules["cloud_server.server"].app = app

    port = int(os.environ.get("PORT", args.port))
    host = os.environ.get("HOST", args.host)

    uvicorn.run(
        "cloud_server.server:app" if args.reload else app,
        host=host,
        port=port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
