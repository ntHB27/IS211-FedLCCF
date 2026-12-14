"""
Leiden Community Detection Clustering Engine for Fed-LCCF.

Computes item-space Leiden community partitions and community centroids:
1. Normalized pairwise item-item cosine similarity matrix S (1682 x 1682, diagonal zeroed),
   with optional mean-centering to remove the positive rating cone before similarity calculation.
2. k-NN undirected graph construction (k=20, positive symmetric weights W_ij = max(S_ij, S_ji)).
3. Modularity-maximizing Leiden community detection (igraph + leidenalg).
4. Validation ensuring complete assignment of all items to communities.
5. Community centroid calculation mu_c in R^32 (excluding uninformative zero-interaction
   placeholders when observed_mask is provided).
"""

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

import igraph as ig
import leidenalg
import numpy as np

logger = logging.getLogger("fedlccf.leiden_engine")

DEFAULT_K_NEIGHBORS = 20
DEFAULT_NUM_ITEMS = 1682
DEFAULT_LATENT_DIM = 32
DEFAULT_RANDOM_SEED = 42


class LeidenClusteringEngine:
    """
    Item latent space clustering engine utilizing Leiden community detection.

    Parameters
    ----------
    k_neighbors : int
        Number of nearest neighbors to connect per item in the k-NN graph (default: 20).
    seed : int
        Random seed for deterministic Leiden partition optimization (default: 42).
    num_items : int
        Number of items in catalog (default: 1682).
    latent_dim : int
        Latent dimension of item factor vectors (default: 32).
    """

    def __init__(
        self,
        k_neighbors: int = DEFAULT_K_NEIGHBORS,
        seed: int = DEFAULT_RANDOM_SEED,
        num_items: int = DEFAULT_NUM_ITEMS,
        latent_dim: int = DEFAULT_LATENT_DIM,
    ) -> None:
        if k_neighbors <= 0:
            raise ValueError(f"k_neighbors must be positive; got {k_neighbors}")
        if num_items <= 0:
            raise ValueError(f"num_items must be positive; got {num_items}")
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive; got {latent_dim}")

        self.k_neighbors = int(k_neighbors)
        self.seed = int(seed)
        self.num_items = int(num_items)
        self.latent_dim = int(latent_dim)

    # --------------------------------------------------------------------------
    # Cosine Similarity Calculation
    # --------------------------------------------------------------------------

    def compute_cosine_similarity(self, item_factors: np.ndarray) -> np.ndarray:
        """
        Compute pairwise cosine similarity matrix S between all item factor vectors.

        Formula:
            S_ij = (v_i . v_j^T) / (||v_i||_2 * ||v_j||_2)
            S_ii = 0.0 (self-similarity zeroed to prevent self-loops)
        """
        V = np.asarray(item_factors, dtype=np.float32)
        if V.shape != (self.num_items, self.latent_dim):
            raise ValueError(
                f"Invalid item_factors shape {V.shape}; expected ({self.num_items}, {self.latent_dim})"
            )

        norms = np.linalg.norm(V, axis=1, keepdims=True)
        norms = np.where(norms < 1e-9, 1e-9, norms)
        V_norm = V / norms

        S = np.dot(V_norm, V_norm.T)
        np.fill_diagonal(S, 0.0)
        np.clip(S, -1.0, 1.0, out=S)

        return S

    # --------------------------------------------------------------------------
    # k-NN Graph Construction
    # --------------------------------------------------------------------------

    def build_knn_graph(
        self,
        similarity_matrix: np.ndarray,
    ) -> Tuple[ig.Graph, int]:
        """
        Construct a symmetric weighted k-NN graph from the cosine similarity matrix.
        """
        S = np.asarray(similarity_matrix, dtype=np.float32)
        if S.shape != (self.num_items, self.num_items):
            raise ValueError(
                f"Invalid similarity_matrix shape {S.shape}; expected ({self.num_items}, {self.num_items})"
            )

        k = min(self.k_neighbors, self.num_items - 1)
        # Vectorized top-k selection across all rows simultaneously
        top_idx = np.argpartition(S, -k, axis=1)[:, -k:]

        edges: List[Tuple[int, int]] = []
        weights: List[float] = []
        seen_edges: Set[Tuple[int, int]] = set()

        for i in range(self.num_items):
            row = S[i]
            candidates = top_idx[i]
            candidates = candidates[np.argsort(row[candidates])[::-1]]

            for j in candidates:
                j_int = int(j)
                if row[j_int] > 0.0 and i != j_int:
                    u = i if i < j_int else j_int
                    v = j_int if i < j_int else i
                    edge = (u, v)
                    if edge not in seen_edges:
                        seen_edges.add(edge)
                        w = float(S[u, v] if S[u, v] >= S[v, u] else S[v, u])
                        edges.append(edge)
                        weights.append(w)

        graph = ig.Graph(n=self.num_items, edges=edges, directed=False)
        graph.es["weight"] = weights

        logger.debug(
            "Constructed k-NN graph: %d vertices, %d edges (k=%d)",
            graph.vcount(),
            graph.ecount(),
            self.k_neighbors,
        )

        return graph, len(edges)

    # --------------------------------------------------------------------------
    # Community Centroid Calculation
    # --------------------------------------------------------------------------

    def compute_centroids(
        self,
        item_factors: np.ndarray,
        community_map: Dict[int, int],
        observed_mask: Optional[np.ndarray] = None,
    ) -> Dict[int, np.ndarray]:
        """
        Calculate the community centroid vector mu_c for each detected community.

        When observed_mask is provided, computes the mean strictly over globally
        observed items in each community (falling back to all community items if none
        in that community have been observed yet).
        """
        V = np.asarray(item_factors, dtype=np.float32)
        centroids: Dict[int, np.ndarray] = {}

        community_items: Dict[int, List[int]] = {}
        for item_id, comm_id in community_map.items():
            community_items.setdefault(comm_id, []).append(item_id)

        for comm_id, items in community_items.items():
            if len(items) == 0:
                continue
            idx_arr = np.asarray(items, dtype=np.int32)
            if observed_mask is not None:
                obs_in_comm = idx_arr[observed_mask[idx_arr]]
                if len(obs_in_comm) > 0:
                    idx_arr = obs_in_comm
            mu_c = np.mean(V[idx_arr], axis=0).astype(np.float32)
            centroids[comm_id] = mu_c

        return centroids

    # --------------------------------------------------------------------------
    # Complete Leiden Clustering Execution
    # --------------------------------------------------------------------------

    def detect_communities(
        self,
        item_factors: np.ndarray,
        center_for_similarity: bool = False,
        observed_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Execute full item-space Leiden community detection pipeline.

        Parameters
        ----------
        item_factors : np.ndarray
            Current aligned item factors matrix of shape (num_items, latent_dim).
        center_for_similarity : bool
            If True, subtracts the global mean vector before computing cosine similarity
            so positive rating cone alignment does not wash out genre geometry (default: False).
        observed_mask : Optional[np.ndarray]
            Optional boolean mask of shape (num_items,) indicating globally observed items.
        """
        V = np.asarray(item_factors, dtype=np.float32)
        if V.shape != (self.num_items, self.latent_dim):
            raise ValueError(
                f"Invalid item_factors shape {V.shape}; expected ({self.num_items}, {self.latent_dim})"
            )

        if center_for_similarity:
            if observed_mask is not None and np.any(observed_mask):
                mean_vec = np.mean(V[observed_mask], axis=0, keepdims=True)
            else:
                mean_vec = np.mean(V, axis=0, keepdims=True)
            V_sim = V - mean_vec
        else:
            V_sim = V

        # Step 1: Pairwise item cosine similarity
        S = self.compute_cosine_similarity(V_sim)

        # Step 2: k-NN graph
        graph, _ = self.build_knn_graph(S)

        # Step 3: Leiden community detection with ModularityVertexPartition
        partition = leidenalg.find_partition(
            graph,
            leidenalg.ModularityVertexPartition,
            weights="weight",
            seed=self.seed,
        )

        membership = list(partition.membership)

        # Step 4: Partition validation
        if len(membership) != self.num_items:
            raise ValueError(
                f"Partition length mismatch: got {len(membership)}, expected {self.num_items}"
            )

        unique_communities = sorted(list(set(membership)))
        num_communities = len(unique_communities)

        if num_communities < 1:
            raise ValueError("Leiden detection produced 0 communities.")

        community_map: Dict[int, int] = {i: int(comm) for i, comm in enumerate(membership)}

        community_sizes: Dict[int, int] = {}
        for comm in membership:
            community_sizes[comm] = community_sizes.get(comm, 0) + 1

        # Step 5: Compute centroids in original factor space V
        centroids = self.compute_centroids(V, community_map, observed_mask=observed_mask)

        modularity_score = float(partition.modularity)

        logger.info(
            "Leiden partition complete: %d communities across %d items (Modularity: %.4f)",
            num_communities,
            self.num_items,
            modularity_score,
        )

        return {
            "community_map": community_map,
            "community_map_str": {str(k): v for k, v in community_map.items()},
            "centroids": centroids,
            "centroids_json": {str(k): v.tolist() for k, v in centroids.items()},
            "num_communities": num_communities,
            "modularity": modularity_score,
            "community_sizes": community_sizes,
        }
