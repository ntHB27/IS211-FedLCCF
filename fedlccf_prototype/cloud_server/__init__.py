"""
Fed-LCCF Cloud Server Package.

Central aggregation server subsystem featuring:
- Thread-safe 4-client barrier synchronization (RoundBarrierManager).
- Item-space Leiden community detection and centroid calculation (LeidenClusteringEngine).
- 3-phase federated aggregation engine (FederatedAggregator).
- FastAPI REST service endpoints (app, create_app).
"""

from fedlccf_prototype.cloud_server.aggregator import (
    DEFAULT_GAMMA,
    DEFAULT_GAMMA_DECAY,
    DEFAULT_INIT_SCALE,
    DEFAULT_LATENT_DIM,
    DEFAULT_NUM_ITEMS,
    DEFAULT_RANDOM_SEED,
    DEFAULT_SERVER_MOMENTUM,
    DEFAULT_SERVER_OPTIMIZER,
    FederatedAggregator,
    PHASE_LEIDEN_TRANSITION,
    PHASE_SHRINKAGE,
    PHASE_WARMUP,
    SUPPORTED_SERVER_OPTIMIZERS,
)
from fedlccf_prototype.cloud_server.barrier import (
    DEFAULT_EXPECTED_CLIENTS,
    RoundBarrierManager,
)
from fedlccf_prototype.cloud_server.leiden_engine import (
    DEFAULT_K_NEIGHBORS,
    DEFAULT_LEIDEN_ITERATIONS,
    DEFAULT_LEIDEN_OBJECTIVE,
    LeidenClusteringEngine,
    SUPPORTED_LEIDEN_OBJECTIVES,
)
from fedlccf_prototype.cloud_server.server import (
    FactorUploadRequest,
    FactorUploadResponse,
    GlobalFactorsResponse,
    HealthResponse,
    RoundStatusResponse,
    app,
    create_app,
)

__all__ = [
    "RoundBarrierManager",
    "DEFAULT_EXPECTED_CLIENTS",
    "LeidenClusteringEngine",
    "DEFAULT_K_NEIGHBORS",
    "DEFAULT_LEIDEN_OBJECTIVE",
    "DEFAULT_LEIDEN_ITERATIONS",
    "SUPPORTED_LEIDEN_OBJECTIVES",
    "FederatedAggregator",
    "DEFAULT_INIT_SCALE",
    "DEFAULT_GAMMA",
    "DEFAULT_GAMMA_DECAY",
    "DEFAULT_RANDOM_SEED",
    "DEFAULT_NUM_ITEMS",
    "DEFAULT_LATENT_DIM",
    "DEFAULT_SERVER_OPTIMIZER",
    "DEFAULT_SERVER_MOMENTUM",
    "SUPPORTED_SERVER_OPTIMIZERS",
    "PHASE_WARMUP",
    "PHASE_LEIDEN_TRANSITION",
    "PHASE_SHRINKAGE",
    "app",
    "create_app",
    "FactorUploadRequest",
    "FactorUploadResponse",
    "GlobalFactorsResponse",
    "RoundStatusResponse",
    "HealthResponse",
]
