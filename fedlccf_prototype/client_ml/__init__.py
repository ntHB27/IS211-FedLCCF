"""
Fed-LCCF Client Machine Learning Subsystem.

Provides on-device Matrix Factorization with pointwise SGD, adaptive L2
regularization, user privacy enforcement, and Cold-Start handling
(Phase 1 observed mean initialization and Phase 3 Leiden centroid anchoring).
"""

from fedlccf_prototype.client_ml.local_mf import (
    ADAPTIVE_LAMBDA_MAP,
    ADAPTIVE_UC_LAMBDA_MAP,
    DEFAULT_EPOCHS_PER_ROUND,
    DEFAULT_INIT_SCALE,
    DEFAULT_LAMBDA_ANCHOR,
    DEFAULT_LATENT_DIM,
    DEFAULT_LEARNING_RATE,
    DEFAULT_NUM_ITEMS,
    DEFAULT_NUM_USERS,
    MatrixFactorization,
)
from fedlccf_prototype.client_ml.client_agent import (
    FederatedClientAgent,
)

__all__ = [
    "DEFAULT_LATENT_DIM",
    "DEFAULT_LEARNING_RATE",
    "DEFAULT_NUM_ITEMS",
    "DEFAULT_NUM_USERS",
    "DEFAULT_LAMBDA_ANCHOR",
    "DEFAULT_INIT_SCALE",
    "DEFAULT_EPOCHS_PER_ROUND",
    "ADAPTIVE_LAMBDA_MAP",
    "ADAPTIVE_UC_LAMBDA_MAP",
    "MatrixFactorization",
    "FederatedClientAgent",
]
