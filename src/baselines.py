"""Baseline feature-to-grid arrangement methods (B0–B4).

Each method computes a fixed permutation array ``perm`` of shape [F] such that
``x_arranged = x[perm]`` reorders features into row-major grid positions.

Methods
-------
B0  Random Arrangement
B1  PCA + Hungarian Assignment
B2  Correlation Hierarchical-Clustering + Hilbert Curve
B3a t-SNE + Hungarian Assignment
B3b UMAP + Hungarian Assignment
B4  IGTD-style Rank Matching (greedy swap)
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.cluster.hierarchy import linkage, leaves_list, optimal_leaf_ordering
from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


# ---------------------------------------------------------------------------
# Hilbert curve utilities
# ---------------------------------------------------------------------------

def _rot(n: int, x: int, y: int, rx: int, ry: int) -> tuple[int, int]:
    """Rotate/flip a quadrant for the Hilbert curve mapping."""
    if ry == 0:
        if rx == 1:
            x = n - 1 - x
            y = n - 1 - y
        x, y = y, x
    return x, y


def _d2xy(n: int, d: int) -> tuple[int, int]:
    """Convert Hilbert curve index *d* to (x, y) on an n x n grid.

    Parameters
    ----------
    n : int
        Side length of the grid.  Must be a power of 2.
    d : int
        Linear index along the Hilbert curve (0-based).

    Returns
    -------
    tuple[int, int]
        (row, col) position on the grid.
    """
    x = y = 0
    s = 1
    while s < n:
        rx = 1 if (d & 2) else 0
        ry = 1 if ((d & 1) ^ rx) else 0  # XOR with rx
        x, y = _rot(s, x, y, rx, ry)
        x += s * rx
        y += s * ry
        d >>= 2
        s <<= 1
    return x, y


def _hilbert_order(H: int, W: int) -> np.ndarray:
    """Return an array of row-major grid indices visited in Hilbert-curve order.

    Because the Hilbert curve requires a power-of-2 side length we use a curve
    of size ``n = 2^ceil(log2(max(H,W)))`` and keep only positions that fall
    inside the ``H x W`` grid.

    Parameters
    ----------
    H, W : int
        Grid height and width.

    Returns
    -------
    np.ndarray
        1-D array of row-major indices in Hilbert-curve traversal order,
        length ``H * W``.
    """
    n = 1
    while n < max(H, W):
        n <<= 1
    order = []
    for d in range(n * n):
        r, c = _d2xy(n, d)
        if r < H and c < W:
            order.append(r * W + c)
    return np.array(order, dtype=np.int64)


# ---------------------------------------------------------------------------
# Hungarian assignment helper
# ---------------------------------------------------------------------------

def _hungarian_assign(coords_2d: np.ndarray, grid_H: int, grid_W: int) -> np.ndarray:
    """Assign F points with 2-D coordinates to grid positions via the
    Hungarian algorithm (minimises total Euclidean displacement).

    Parameters
    ----------
    coords_2d : np.ndarray, shape [F, 2]
        2-D coordinates for each feature.
    grid_H, grid_W : int
        Grid dimensions.  ``grid_H * grid_W >= F``.

    Returns
    -------
    np.ndarray, shape [F], dtype int64
        ``perm[f]`` is the row-major grid index assigned to feature *f*.
    """
    F = coords_2d.shape[0]

    # Normalise feature coordinates to [0, grid_H-1] x [0, grid_W-1]
    mins = coords_2d.min(axis=0)
    maxs = coords_2d.max(axis=0)
    span = maxs - mins
    span[span == 0] = 1.0  # avoid division by zero
    normed = (coords_2d - mins) / span  # [0, 1]
    normed[:, 0] *= (grid_H - 1)
    normed[:, 1] *= (grid_W - 1)

    # Grid positions (only first F positions in row-major order)
    grid_positions = np.zeros((F, 2), dtype=np.float64)
    for i in range(F):
        grid_positions[i, 0] = i // grid_W      # row
        grid_positions[i, 1] = i % grid_W        # col

    # Cost matrix: Euclidean distance between each feature and each grid slot
    # Shape [F_features, F_grid_slots]
    diff = normed[:, None, :] - grid_positions[None, :, :]  # [F, F, 2]
    cost = np.sqrt((diff ** 2).sum(axis=2))  # [F, F]

    _, col_ind = linear_sum_assignment(cost)
    # col_ind[f] = which grid slot feature f is assigned to
    # But grid slot j has row-major index j (since we used first F positions)
    perm = col_ind.astype(np.int64)
    return perm


# ---------------------------------------------------------------------------
# B0: Random Arrangement
# ---------------------------------------------------------------------------

def random_arrangement(N: int, seed: int = 42) -> np.ndarray:
    """Return a random permutation of ``N`` feature indices.

    Parameters
    ----------
    N : int
        Number of features.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray, shape [N], dtype int64
        Random permutation.  ``perm[i]`` is the row-major grid position
        for feature *i*.
    """
    rng = np.random.RandomState(seed)
    return rng.permutation(N).astype(np.int64)


# ---------------------------------------------------------------------------
# B1: PCA-based Arrangement
# ---------------------------------------------------------------------------

def pca_arrangement(X_train: np.ndarray, grid_H: int, grid_W: int) -> np.ndarray:
    """Arrange features by PCA loadings + Hungarian assignment.

    1. PCA on ``X_train.T`` (genes as samples, cells as features) -> 2 PCs.
    2. Each gene gets a 2-D coordinate from its PC1/PC2 loading.
    3. Hungarian assignment minimises Euclidean displacement to grid positions.

    Parameters
    ----------
    X_train : np.ndarray, shape [n_samples, F]
        Training data (samples x features).
    grid_H, grid_W : int
        Grid dimensions.

    Returns
    -------
    np.ndarray, shape [F], dtype int64
    """
    # PCA on X_train.T: genes as samples (F x n_samples)
    pca = PCA(n_components=2)
    coords = pca.fit_transform(X_train.T)  # [F, 2]
    return _hungarian_assign(coords, grid_H, grid_W)


# ---------------------------------------------------------------------------
# B2: Correlation + Hierarchical Clustering + Hilbert Curve
# ---------------------------------------------------------------------------

def correlation_hclust_arrangement(
    X_train: np.ndarray,
    grid_H: int,
    grid_W: int,
) -> np.ndarray:
    """Arrange features via correlation-based hierarchical clustering mapped
    through a Hilbert curve onto the 2-D grid.

    Steps:
    1. Pearson correlation matrix C of features.
    2. Ward-linkage hierarchical clustering on distance ``1 - |C|``.
    3. Optimal leaf ordering for a coherent 1-D sequence.
    4. Map leaf order to grid via Hilbert-curve filling.

    Parameters
    ----------
    X_train : np.ndarray, shape [n_samples, F]
    grid_H, grid_W : int

    Returns
    -------
    np.ndarray, shape [F], dtype int64
    """
    print("[B2] Computing correlation matrix ...")
    F = X_train.shape[1]
    C = np.corrcoef(X_train.T)  # [F, F]
    # Replace NaN with 0 (constant features)
    C = np.nan_to_num(C, nan=0.0)

    # Distance = 1 - |correlation|
    dist_mat = 1.0 - np.abs(C)
    np.fill_diagonal(dist_mat, 0.0)
    # Ensure symmetry and non-negativity
    dist_mat = np.clip((dist_mat + dist_mat.T) / 2.0, 0.0, None)

    print("[B2] Running hierarchical clustering (Ward) ...")
    condensed = squareform(dist_mat, checks=False)
    Z = linkage(condensed, method='ward')

    print("[B2] Optimal leaf ordering ...")
    Z_opt = optimal_leaf_ordering(Z, condensed)
    leaf_order = leaves_list(Z_opt)  # 1-D order of feature indices

    # Hilbert curve order for the grid
    print("[B2] Mapping to Hilbert curve ...")
    hilbert = _hilbert_order(grid_H, grid_W)  # row-major indices in Hilbert order

    # perm[feature_index] = grid_position
    perm = np.empty(F, dtype=np.int64)
    for rank, feat_idx in enumerate(leaf_order):
        if rank < len(hilbert):
            perm[feat_idx] = hilbert[rank]
        else:
            # Shouldn't happen if H*W >= F, but guard anyway
            perm[feat_idx] = rank

    print("[B2] Done.")
    return perm


# ---------------------------------------------------------------------------
# B3a: t-SNE + Hungarian Assignment
# ---------------------------------------------------------------------------

def tsne_arrangement(
    X_train: np.ndarray,
    grid_H: int,
    grid_W: int,
    perplexity: float = 30.0,
    seed: int = 42,
) -> np.ndarray:
    """Arrange features by t-SNE embedding of correlation distances + Hungarian.

    Parameters
    ----------
    X_train : np.ndarray, shape [n_samples, F]
    grid_H, grid_W : int
    perplexity : float
    seed : int

    Returns
    -------
    np.ndarray, shape [F], dtype int64
    """
    F = X_train.shape[1]
    print("[B3a/t-SNE] Computing correlation distance matrix ...")
    C = np.corrcoef(X_train.T)
    C = np.nan_to_num(C, nan=0.0)
    dist = 1.0 - np.abs(C)
    np.fill_diagonal(dist, 0.0)
    dist = np.clip((dist + dist.T) / 2.0, 0.0, None)

    # Clamp perplexity for small F
    effective_perp = min(perplexity, max(1.0, (F - 1) / 3.0))

    print(f"[B3a/t-SNE] Running t-SNE (perplexity={effective_perp:.1f}) ...")
    tsne = TSNE(
        n_components=2,
        metric='precomputed',
        perplexity=effective_perp,
        random_state=seed,
        init='random',
    )
    coords = tsne.fit_transform(dist)  # [F, 2]

    print("[B3a/t-SNE] Hungarian assignment ...")
    perm = _hungarian_assign(coords, grid_H, grid_W)
    print("[B3a/t-SNE] Done.")
    return perm


# ---------------------------------------------------------------------------
# B3b: UMAP + Hungarian Assignment
# ---------------------------------------------------------------------------

def umap_arrangement(
    X_train: np.ndarray,
    grid_H: int,
    grid_W: int,
    n_neighbors: int = 15,
    seed: int = 42,
) -> np.ndarray:
    """Arrange features by UMAP embedding of correlation distances + Hungarian.

    Parameters
    ----------
    X_train : np.ndarray, shape [n_samples, F]
    grid_H, grid_W : int
    n_neighbors : int
    seed : int

    Returns
    -------
    np.ndarray, shape [F], dtype int64
    """
    import umap as umap_lib

    F = X_train.shape[1]
    print("[B3b/UMAP] Computing correlation distance matrix ...")
    C = np.corrcoef(X_train.T)
    C = np.nan_to_num(C, nan=0.0)
    dist = 1.0 - np.abs(C)
    np.fill_diagonal(dist, 0.0)
    dist = np.clip((dist + dist.T) / 2.0, 0.0, None)

    effective_neighbors = min(n_neighbors, F - 1)

    print(f"[B3b/UMAP] Running UMAP (n_neighbors={effective_neighbors}) ...")
    reducer = umap_lib.UMAP(
        n_components=2,
        metric='precomputed',
        n_neighbors=effective_neighbors,
        random_state=seed,
    )
    coords = np.asarray(reducer.fit_transform(dist))  # [F, 2]

    print("[B3b/UMAP] Hungarian assignment ...")
    perm = _hungarian_assign(coords, grid_H, grid_W)  # pyright: ignore[reportArgumentType]
    print("[B3b/UMAP] Done.")
    return perm


# ---------------------------------------------------------------------------
# B4: IGTD-style Rank Matching
# ---------------------------------------------------------------------------

def igtd_arrangement(
    X_train: np.ndarray,
    grid_H: int,  # noqa: ARG001 — part of public API, grid_W suffices for row-major
    grid_W: int,
    max_iters: int = 2000,
    seed: int = 42,
) -> np.ndarray:
    """IGTD-style iterative greedy swap to match feature-distance ranks with
    grid-distance ranks.

    Steps:
    1. Feature distance ``D_feat = 1 - |corr|``.
    2. Grid distance (Euclidean between row-major positions, first F slots).
    3. Convert both to rank matrices.
    4. Start from random permutation; greedily swap pairs to reduce rank
       discrepancy.

    Parameters
    ----------
    X_train : np.ndarray, shape [n_samples, F]
    grid_H, grid_W : int
    max_iters : int
    seed : int

    Returns
    -------
    np.ndarray, shape [F], dtype int64
    """
    F = X_train.shape[1]
    rng = np.random.RandomState(seed)

    # --- Feature distance (1 - |corr|) ---
    print("[B4/IGTD] Computing feature distance matrix ...")
    C = np.corrcoef(X_train.T)
    C = np.nan_to_num(C, nan=0.0)
    D_feat = 1.0 - np.abs(C)
    np.fill_diagonal(D_feat, 0.0)

    # --- Grid distance (Euclidean between first F row-major positions) ---
    grid_coords = np.zeros((F, 2), dtype=np.float64)
    for i in range(F):
        grid_coords[i, 0] = i // grid_W
        grid_coords[i, 1] = i % grid_W
    diff = grid_coords[:, None, :] - grid_coords[None, :, :]
    D_grid = np.sqrt((diff ** 2).sum(axis=2))

    # --- Rank matrices ---
    print("[B4/IGTD] Computing rank matrices ...")
    def _rank_matrix(M: np.ndarray) -> np.ndarray:
        """Convert symmetric distance matrix to rank matrix (per-row ranks)."""
        R = np.zeros_like(M, dtype=np.float64)
        for i in range(M.shape[0]):
            order = np.argsort(M[i])
            ranks = np.empty_like(order, dtype=np.float64)
            ranks[order] = np.arange(len(order), dtype=np.float64)
            R[i] = ranks
        return R

    R_feat = _rank_matrix(D_feat)
    R_grid = _rank_matrix(D_grid)

    # --- Greedy swap optimisation ---
    print("[B4/IGTD] Starting greedy swap optimisation ...")
    perm = rng.permutation(F).astype(np.int64)  # perm[f] = grid slot for feature f

    # Current rank discrepancy: sum |R_feat[i,j] - R_grid[perm[i], perm[j]]|
    def _total_discrepancy(perm: np.ndarray) -> float:
        # Build the permuted grid-rank matrix rows/cols
        R_grid_perm = R_grid[np.ix_(perm, perm)]
        return np.abs(R_feat - R_grid_perm).sum()

    best_disc = _total_discrepancy(perm)
    no_improve = 0

    for it in range(max_iters):
        # Pick random pair
        i, j = rng.choice(F, size=2, replace=False)

        # Compute change in discrepancy from swapping perm[i] and perm[j]
        # Only rows/cols i and j are affected in the permuted grid-rank matrix
        # For efficiency, compute partial delta instead of full recomputation
        old_contrib = 0.0
        new_contrib = 0.0
        pi, pj = perm[i], perm[j]
        for k in range(F):
            pk = perm[k]
            if k == i or k == j:
                continue
            # Old: feature pair (i,k) -> grid pair (pi, pk)
            #      feature pair (j,k) -> grid pair (pj, pk)
            old_contrib += abs(R_feat[i, k] - R_grid[pi, pk])
            old_contrib += abs(R_feat[k, i] - R_grid[pk, pi])
            old_contrib += abs(R_feat[j, k] - R_grid[pj, pk])
            old_contrib += abs(R_feat[k, j] - R_grid[pk, pj])
            # New: feature pair (i,k) -> grid pair (pj, pk)  (swapped)
            #      feature pair (j,k) -> grid pair (pi, pk)
            new_contrib += abs(R_feat[i, k] - R_grid[pj, pk])
            new_contrib += abs(R_feat[k, i] - R_grid[pk, pj])
            new_contrib += abs(R_feat[j, k] - R_grid[pi, pk])
            new_contrib += abs(R_feat[k, j] - R_grid[pk, pi])

        # Also the (i,j) pair itself
        old_contrib += abs(R_feat[i, j] - R_grid[pi, pj])
        old_contrib += abs(R_feat[j, i] - R_grid[pj, pi])
        new_contrib += abs(R_feat[i, j] - R_grid[pj, pi])
        new_contrib += abs(R_feat[j, i] - R_grid[pi, pj])

        delta = new_contrib - old_contrib

        if delta < -1e-12:
            perm[i], perm[j] = perm[j], perm[i]
            best_disc += delta
            no_improve = 0
        else:
            no_improve += 1

        if (it + 1) % 500 == 0:
            print(f"[B4/IGTD] iter {it + 1}/{max_iters}  discrepancy={best_disc:.1f}  "
                  f"no_improve={no_improve}")

        if no_improve >= 200:
            print(f"[B4/IGTD] Early stop at iter {it + 1} (no improvement for 200 iters).")
            break

    print("[B4/IGTD] Done.")
    return perm


# ---------------------------------------------------------------------------
# Compute all baselines
# ---------------------------------------------------------------------------

def compute_all_baselines(
    X_train: np.ndarray,
    grid_H: int,
    grid_W: int,
    seeds: list | None = None,
) -> dict[str, np.ndarray]:
    """Run every baseline and return a dict of permutation arrays.

    Parameters
    ----------
    X_train : np.ndarray, shape [n_samples, F]
        Training data.
    grid_H, grid_W : int
        Target grid dimensions.
    seeds : list of int, optional
        Seeds for B0 random baselines.  Defaults to ``[0, 1, 2, 3, 4]``.

    Returns
    -------
    dict[str, np.ndarray]
        Keys: ``B0_seed0`` … ``B0_seed4``, ``B1_pca``, ``B2_hclust_hilbert``,
        ``B3a_tsne``, ``B3b_umap``, ``B4_igtd``.
    """
    if seeds is None:
        seeds = [0, 1, 2, 3, 4]

    F = X_train.shape[1]
    results: dict[str, np.ndarray] = {}

    # B0: Random (multiple seeds)
    for s in seeds:
        results[f"B0_seed{s}"] = random_arrangement(F, seed=s)

    # B1: PCA
    print("=== B1: PCA arrangement ===")
    results["B1_pca"] = pca_arrangement(X_train, grid_H, grid_W)

    # B2: Correlation hierarchical clustering + Hilbert
    print("=== B2: Correlation + HClust + Hilbert ===")
    results["B2_hclust_hilbert"] = correlation_hclust_arrangement(X_train, grid_H, grid_W)

    # B3a: t-SNE
    print("=== B3a: t-SNE arrangement ===")
    results["B3a_tsne"] = tsne_arrangement(X_train, grid_H, grid_W)

    # B3b: UMAP
    print("=== B3b: UMAP arrangement ===")
    results["B3b_umap"] = umap_arrangement(X_train, grid_H, grid_W)

    # B4: IGTD
    print("=== B4: IGTD arrangement ===")
    results["B4_igtd"] = igtd_arrangement(X_train, grid_H, grid_W)

    return results
