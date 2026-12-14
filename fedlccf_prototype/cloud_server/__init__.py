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
    DEFAULT_LATENT_DIM,
    DEFAULT_NUM_ITEMS,
    FederatedAggregator,
    PHASE_LEIDEN_TRANSITION,
    PHASE_SHRINKAGE,
    PHASE_WARMUP,
)
from fedlccf_prototype.cloud_server.barrier import (
    DEFAULT_EXPECTED_CLIENTS,
    RoundBarrierManager,
)
from fedlccf_prototype.cloud_server.leiden_engine import (
    DEFAULT_K_NEIGHBORS,
    LeidenClusteringEngine,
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
    "FederatedAggregator",
    "DEFAULT_GAMMA",
    "DEFAULT_NUM_ITEMS",
    "DEFAULT_LATENT_DIM",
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
