"""Experiment runner for feature arrangement comparison.

Compares six feature-to-grid arrangement strategies (B0--B5) using the same
convolutional VAE backbone.  B0--B4 use fixed arrangements computed from data
statistics; B5 learns the arrangement end-to-end via Gumbel-Sinkhorn.

Usage:
    python experiments/run_experiment.py --dataset pbmc3k --method B5 --epochs 100
    python experiments/run_experiment.py --dataset pbmc3k --method all --epochs 100
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Path setup -- allow running from repo root: ``python experiments/run_experiment.py``
# ---------------------------------------------------------------------------
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.sinkhorn_vae import (
    EPSILON,
    Decoder,
    Encoder,
    SinkhornVAE,
    choose_grid_size,
    compute_loss,
    evaluate,
    train_sinkhorn_vae,
)
from src.data.loaders import load_pbmc3k, load_mini_tms


# ===================================================================
# Baseline arrangement functions (B0--B4)
# ===================================================================
# These are self-contained here so the experiment runner has no dependency
# on a separate ``src.baselines`` package (which may be created later).
# ===================================================================


def random_arrangement(N: int, seed: int = 42) -> np.ndarray:
    """B0: Random permutation of features to grid positions.

    Args:
        N: Number of features.
        seed: Random seed.

    Returns:
        perm: [N] integer array -- perm[i] is the grid position for feature i.
    """
    rng = np.random.RandomState(seed)
    return rng.permutation(N)


def pca_arrangement(X_train: np.ndarray, grid_H: int, grid_W: int) -> np.ndarray:
    """B1: PCA-based arrangement via Hungarian assignment.

    1. Compute PC1/PC2 loadings of the features (genes).
    2. Map gene 2D coordinates to grid positions via linear sum assignment.

    Args:
        X_train: [n_cells, N] training expression matrix.
        grid_H: Grid height.
        grid_W: Grid width.

    Returns:
        perm: [N] integer array.
    """
    from sklearn.decomposition import PCA

    N = X_train.shape[1]
    # PCA on transposed data: each feature is a sample, each cell is a dimension
    pca = PCA(n_components=2)
    coords_2d = pca.fit_transform(X_train.T)  # [N, 2]

    # Normalize to [0, grid_H-1] x [0, grid_W-1]
    for dim in range(2):
        lo, hi = coords_2d[:, dim].min(), coords_2d[:, dim].max()
        if hi - lo > 1e-12:
            coords_2d[:, dim] = (coords_2d[:, dim] - lo) / (hi - lo)
        else:
            coords_2d[:, dim] = 0.5
    coords_2d[:, 0] *= grid_H - 1
    coords_2d[:, 1] *= grid_W - 1

    return _hungarian_grid_assign(coords_2d, N, grid_H, grid_W)


def correlation_hclust_arrangement(
    X_train: np.ndarray, grid_H: int, grid_W: int
) -> np.ndarray:
    """B2: Correlation hierarchical clustering + Hilbert-curve fill.

    1. Compute Pearson correlation matrix.
    2. Ward hierarchical clustering on distance = 1 - |corr|.
    3. Optimal leaf ordering gives a 1D order.
    4. Fill grid in raster order (a simple approximation of Hilbert curve).

    Args:
        X_train: [n_cells, N] training expression matrix.
        grid_H: Grid height.
        grid_W: Grid width.

    Returns:
        perm: [N] integer array.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage, optimal_leaf_ordering
    from scipy.spatial.distance import squareform

    N = X_train.shape[1]
    corr = np.corrcoef(X_train.T)  # [N, N]
    np.fill_diagonal(corr, 1.0)
    # Clamp to valid range for distance computation
    corr = np.clip(corr, -1.0, 1.0)
    dist = 1.0 - np.abs(corr)
    np.fill_diagonal(dist, 0.0)
    # Ensure non-negative for condensed distance
    dist = np.maximum(dist, 0.0)
    dist_condensed = squareform(dist, checks=False)

    Z = linkage(dist_condensed, method="ward")
    try:
        Z_ordered = optimal_leaf_ordering(Z, dist_condensed)
        leaf_order = leaves_list(Z_ordered)
    except Exception:
        # Fallback if optimal leaf ordering fails
        leaf_order = leaves_list(Z)

    # Map 1D leaf order to 2D grid (raster / snake order)
    perm = np.zeros(N, dtype=int)
    grid_idx = 0
    for rank, feat_idx in enumerate(leaf_order):
        if rank < N:
            perm[feat_idx] = rank  # feature feat_idx -> grid position rank
    return perm


def tsne_arrangement(
    X_train: np.ndarray, grid_H: int, grid_W: int, seed: int = 42
) -> np.ndarray:
    """B3a: t-SNE 2D embedding + Hungarian assignment.

    Args:
        X_train: [n_cells, N] training expression matrix.
        grid_H: Grid height.
        grid_W: Grid width.
        seed: Random seed.

    Returns:
        perm: [N] integer array.
    """
    from sklearn.manifold import TSNE

    N = X_train.shape[1]
    corr = np.corrcoef(X_train.T)
    corr = np.nan_to_num(corr, nan=0.0)
    corr = np.clip(corr, -1.0, 1.0)
    dist = 1.0 - np.abs(corr)
    np.fill_diagonal(dist, 0.0)
    dist = np.maximum(dist, 0.0)

    # Use precomputed distance matrix
    perplexity = min(30, N - 1)
    tsne = TSNE(
        n_components=2,
        metric="precomputed",
        perplexity=perplexity,
        random_state=seed,
        init="random",
    )
    coords_2d = tsne.fit_transform(dist)  # [N, 2]

    # Normalize
    for dim in range(2):
        lo, hi = coords_2d[:, dim].min(), coords_2d[:, dim].max()
        if hi - lo > 1e-12:
            coords_2d[:, dim] = (coords_2d[:, dim] - lo) / (hi - lo)
        else:
            coords_2d[:, dim] = 0.5
    coords_2d[:, 0] *= grid_H - 1
    coords_2d[:, 1] *= grid_W - 1

    return _hungarian_grid_assign(coords_2d, N, grid_H, grid_W)


def umap_arrangement(
    X_train: np.ndarray, grid_H: int, grid_W: int, seed: int = 42
) -> np.ndarray:
    """B3b: UMAP 2D embedding + Hungarian assignment.

    Args:
        X_train: [n_cells, N] training expression matrix.
        grid_H: Grid height.
        grid_W: Grid width.
        seed: Random seed.

    Returns:
        perm: [N] integer array.
    """
    import umap

    N = X_train.shape[1]
    corr = np.corrcoef(X_train.T)
    corr = np.nan_to_num(corr, nan=0.0)
    corr = np.clip(corr, -1.0, 1.0)
    dist = 1.0 - np.abs(corr)
    np.fill_diagonal(dist, 0.0)
    dist = np.maximum(dist, 0.0)

    reducer = umap.UMAP(
        n_components=2,
        metric="precomputed",
        random_state=seed,
        n_neighbors=min(15, N - 1),
    )
    coords_2d = reducer.fit_transform(dist)  # [N, 2]

    # Normalize
    for dim in range(2):
        lo, hi = coords_2d[:, dim].min(), coords_2d[:, dim].max()
        if hi - lo > 1e-12:
            coords_2d[:, dim] = (coords_2d[:, dim] - lo) / (hi - lo)
        else:
            coords_2d[:, dim] = 0.5
    coords_2d[:, 0] *= grid_H - 1
    coords_2d[:, 1] *= grid_W - 1

    return _hungarian_grid_assign(coords_2d, N, grid_H, grid_W)


def igtd_arrangement(
    X_train: np.ndarray,
    grid_H: int,
    grid_W: int,
    max_iters: int = 2000,
    seed: int = 42,
) -> np.ndarray:
    """B4: IGTD-style rank matching via greedy swaps.

    Minimizes rank discrepancy between feature distance and grid distance
    by iteratively swapping feature-to-position assignments.

    Args:
        X_train: [n_cells, N] training expression matrix.
        grid_H: Grid height.
        grid_W: Grid width.
        max_iters: Maximum swap iterations.
        seed: Random seed.

    Returns:
        perm: [N] integer array.
    """
    rng = np.random.RandomState(seed)
    N = X_train.shape[1]

    # Feature distance: 1 - |corr|
    corr = np.corrcoef(X_train.T)
    corr = np.clip(corr, -1.0, 1.0)
    D_feat = 1.0 - np.abs(corr)
    np.fill_diagonal(D_feat, 0.0)

    # Grid distance: Euclidean on grid positions
    grid_positions = np.array(
        [(i // grid_W, i % grid_W) for i in range(N)], dtype=np.float64
    )
    D_grid = np.sqrt(
        ((grid_positions[:, None, :] - grid_positions[None, :, :]) ** 2).sum(axis=2)
    )

    # Feature distance ranks (upper triangle)
    triu_idx = np.triu_indices(N, k=1)
    feat_ranks = D_feat[triu_idx].argsort().argsort().astype(np.float64)

    # Initialize with random assignment
    perm = rng.permutation(N)

    def _rank_discrepancy(p: np.ndarray) -> float:
        """Sum of |feat_rank - grid_rank| for all pairs."""
        D_grid_perm = D_grid[np.ix_(p, p)]
        grid_ranks = D_grid_perm[triu_idx].argsort().argsort().astype(np.float64)
        return float(np.abs(feat_ranks - grid_ranks).sum())

    best_score = _rank_discrepancy(perm)
    best_perm = perm.copy()

    for it in range(max_iters):
        # Pick two random features and try swapping
        i, j = rng.choice(N, size=2, replace=False)
        perm[i], perm[j] = perm[j], perm[i]
        score = _rank_discrepancy(perm)
        if score < best_score:
            best_score = score
            best_perm = perm.copy()
        else:
            # Revert swap
            perm[i], perm[j] = perm[j], perm[i]

        if (it + 1) % 500 == 0:
            print(f"    [IGTD] iter {it + 1}/{max_iters}, score={best_score:.0f}")

    return best_perm


def _hungarian_grid_assign(
    coords_2d: np.ndarray, N: int, grid_H: int, grid_W: int
) -> np.ndarray:
    """Assign N features with 2D coordinates to N grid positions using the
    Hungarian algorithm (minimizing total Euclidean displacement).

    Args:
        coords_2d: [N, 2] feature coordinates (already scaled to grid range).
        N: Number of features.
        grid_H: Grid height.
        grid_W: Grid width.

    Returns:
        perm: [N] integer array where perm[i] = grid position for feature i.
    """
    # Grid positions (row-major)
    grid_positions = np.array(
        [(i // grid_W, i % grid_W) for i in range(N)], dtype=np.float64
    )

    # Cost matrix: Euclidean distance from feature coord to each grid position
    cost = np.sqrt(
        ((coords_2d[:, None, :] - grid_positions[None, :, :]) ** 2).sum(axis=2)
    )  # [N, N]

    row_ind, col_ind = linear_sum_assignment(cost)
    perm = np.zeros(N, dtype=int)
    perm[row_ind] = col_ind
    return perm


# ===================================================================
# FixedArrangementVAE -- Conv-VAE with a pre-determined permutation
# ===================================================================


class FixedArrangementVAE(nn.Module):
    """Convolutional VAE with a fixed (non-learnable) feature arrangement.

    Uses the **same** Encoder / Decoder architecture as SinkhornVAE so that
    reconstruction quality differences are attributable solely to the
    arrangement strategy, not the network capacity.

    Tensor shape ledger (example N=2000, H=W=48, K=32):
        x       : [B, N]
        x_arr   : [B, N]           = x[:, perm]
        x_pad   : [B, H*W]         (zero-padded)
        I       : [B, 1, H, W]     (feature image)
        mu      : [B, K]
        log_var : [B, K]
        z       : [B, K]           (reparameterised)
        I_hat   : [B, 1, H, W]     (reconstruction)

    Args:
        N: Number of features.
        perm: Integer array [N] mapping feature index -> grid position.
        grid_H: Grid height (if None, auto-computed via choose_grid_size).
        grid_W: Grid width  (if None, auto-computed via choose_grid_size).
        latent_dim: VAE latent dimension.
        decoder_activation: 'sigmoid' or 'identity'.
    """

    def __init__(
        self,
        N: int,
        perm: np.ndarray,
        grid_H: Optional[int] = None,
        grid_W: Optional[int] = None,
        latent_dim: int = 32,
        decoder_activation: Literal["sigmoid", "identity"] = "sigmoid",
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        self.N = N
        if grid_H is None or grid_W is None:
            grid_H, grid_W = choose_grid_size(N)
        self.H = grid_H
        self.W = grid_W
        self.latent_dim = latent_dim

        assert len(perm) == N, f"perm length {len(perm)} != N={N}"

        # Store the fixed permutation as a non-learnable buffer (int64 for indexing)
        self.register_buffer("perm", torch.from_numpy(np.asarray(perm, dtype=np.int64)))

        # Encoder / Decoder -- identical architecture to SinkhornVAE
        self.encoder = Encoder(self.H, self.W, latent_dim, base_channels)
        self.decoder = Decoder(self.H, self.W, latent_dim, decoder_activation, base_channels)

        # Valid-pixel mask for reconstruction loss [1, 1, H, W]
        mask = torch.zeros(1, 1, self.H, self.W)
        for i in range(N):
            r, c = divmod(i, self.W)
            mask[0, 0, r, c] = 1.0
        self.register_buffer("recon_mask", mask)

        print(
            f"FixedArrangementVAE: N={N}, grid={self.H}x{self.W}={self.H * self.W}, "
            f"pad={self.H * self.W - N}, latent={latent_dim}, "
            f"activation={decoder_activation}"
        )

    # ----- reparameterize ----------------------------------------------------

    def reparameterize(
        self, mu: torch.Tensor, log_var: torch.Tensor
    ) -> torch.Tensor:
        """VAE reparameterization trick: z = mu + sigma * eps."""
        std = torch.exp(0.5 * log_var)
        return mu + std * torch.randn_like(std)

    # ----- forward -----------------------------------------------------------

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass with fixed arrangement.

        Args:
            x: [B, N] input feature vectors.

        Returns:
            (I, I_hat, mu, log_var)
        """
        # Apply fixed permutation: x_arr[b, i] = x[b, perm[i]]
        # perm maps feature-index -> grid-slot, so we rearrange columns of x.
        x_arr = x[:, self.perm]  # [B, N]

        # Pad to grid size
        if self.N < self.H * self.W:
            x_arr = F.pad(x_arr, (0, self.H * self.W - self.N))  # [B, H*W]

        # Reshape to image
        I = x_arr.reshape(-1, 1, self.H, self.W)  # [B, 1, H, W]

        # VAE
        mu, log_var = self.encoder(I)
        z = self.reparameterize(mu, log_var)
        I_hat = self.decoder(z)

        return I, I_hat, mu, log_var


# ===================================================================
# Training loop for FixedArrangementVAE (B0--B4)
# ===================================================================


def train_fixed_vae(
    model: FixedArrangementVAE,
    dataloader: DataLoader,
    device: torch.device,
    num_epochs: int = 100,
    lr: float = 1e-3,
    beta: float = 1.0,
) -> List[Dict[str, float]]:
    """Train a FixedArrangementVAE.

    Loss = L_recon + beta * L_KL  (no permutation entropy term).

    Args:
        model: FixedArrangementVAE instance (already on *device*).
        dataloader: Training data loader.
        device: Torch device.
        num_epochs: Training epochs.
        lr: Learning rate.
        beta: KL weight.

    Returns:
        history: Per-epoch average losses.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: List[Dict[str, float]] = []
    mask = model.recon_mask  # [1, 1, H, W]

    for epoch in range(num_epochs):
        model.train()
        epoch_losses: Dict[str, float] = {}

        for batch in dataloader:
            x = batch[0].to(device)
            I, I_hat, mu, log_var = model(x)

            # Masked reconstruction loss: sum over valid pixels per sample, mean over batch
            diff_sq = (I_hat - I) ** 2
            recon_loss = (diff_sq * mask).sum(dim=(1, 2, 3)).mean()

            # KL divergence
            kl_loss = -0.5 * torch.mean(
                torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1)
            )

            total_loss = recon_loss + beta * kl_loss

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            loss_dict = {
                "total": total_loss.item(),
                "recon": recon_loss.item(),
                "kl": kl_loss.item(),
            }
            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v

        n_batches = len(dataloader)
        avg = {k: v / n_batches for k, v in epoch_losses.items()}
        history.append(avg)

        if (epoch + 1) % 10 == 0:
            print(
                f"  [Fixed] Epoch {epoch + 1}/{num_epochs} | "
                f"recon={avg['recon']:.4f} | kl={avg['kl']:.4f}"
            )

    return history


# ===================================================================
# Evaluation helpers
# ===================================================================


def evaluate_fixed_vae(
    model: FixedArrangementVAE,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate a FixedArrangementVAE on a dataset.

    Mirrors the interface of ``src.models.sinkhorn_vae.evaluate`` but
    without permutation-specific metrics.

    Returns:
        Dictionary with 'mse', 'mae', 'mean_r2', 'per_gene_r2'.
    """
    model.eval()
    mask = model.recon_mask  # [1, 1, H, W]
    num_valid = mask.sum().item()
    mask_flat = mask.reshape(-1).bool()

    mse_sum = 0.0
    mae_sum = 0.0
    n_samples = 0

    sum_y: Optional[torch.Tensor] = None
    sum_y2: Optional[torch.Tensor] = None
    sum_res2: Optional[torch.Tensor] = None

    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            B = x.shape[0]
            I, I_hat, _, _ = model(x)

            diff = I_hat - I
            mse_sum += ((diff ** 2) * mask).sum().item()
            mae_sum += (diff.abs() * mask).sum().item()
            n_samples += B

            I_flat = I.reshape(B, -1)[:, mask_flat]
            I_hat_flat = I_hat.reshape(B, -1)[:, mask_flat]

            if sum_y is None:
                gene_count = I_flat.shape[1]
                sum_y = torch.zeros(gene_count, device=device)
                sum_y2 = torch.zeros(gene_count, device=device)
                sum_res2 = torch.zeros(gene_count, device=device)

            sum_y += I_flat.sum(dim=0)
            sum_y2 += (I_flat ** 2).sum(dim=0)
            sum_res2 += ((I_flat - I_hat_flat) ** 2).sum(dim=0)

    if sum_y is None or sum_y2 is None or sum_res2 is None:
        raise RuntimeError("Dataloader yielded no batches.")

    n = float(n_samples)
    mean_y = sum_y / n
    ss_tot = sum_y2 - n * mean_y ** 2
    ss_res = sum_res2
    per_gene_r2 = torch.where(
        ss_tot > EPSILON,
        1.0 - ss_res / ss_tot,
        torch.zeros_like(ss_tot),
    )

    return {
        "mse": mse_sum / (n_samples * num_valid),
        "mae": mae_sum / (n_samples * num_valid),
        "mean_r2": per_gene_r2.mean().item(),
        "per_gene_r2": per_gene_r2.cpu().numpy().tolist(),
    }


def compute_feature_proximity(
    X_train: np.ndarray,
    perm: np.ndarray,
    grid_H: int,
    grid_W: int,
    k: int = 10,
) -> float:
    """Compute mean grid distance between top-k correlated feature pairs.

    For each feature, find its top-k most correlated partners (by absolute
    Pearson correlation on the training data), then measure the mean
    Euclidean grid distance to those partners under the given arrangement.

    Lower values indicate better locality preservation.

    Args:
        X_train: [n_cells, N] training expression matrix.
        perm: [N] feature-to-grid-position mapping.
        grid_H: Grid height.
        grid_W: Grid width.
        k: Number of top correlated neighbours to consider.

    Returns:
        Mean grid distance (float).
    """
    N = X_train.shape[1]
    corr = np.abs(np.corrcoef(X_train.T))  # [N, N]
    np.fill_diagonal(corr, 0.0)  # exclude self-correlation

    # Grid positions of each feature under the arrangement
    # perm[i] = grid slot for feature i
    grid_positions = np.zeros((N, 2), dtype=np.float64)
    for i in range(N):
        slot = perm[i]
        grid_positions[i, 0] = slot // grid_W
        grid_positions[i, 1] = slot % grid_W

    total_dist = 0.0
    for i in range(N):
        # top-k most correlated features (excluding self)
        top_k_idx = np.argsort(corr[i])[-k:]
        dists = np.sqrt(((grid_positions[top_k_idx] - grid_positions[i]) ** 2).sum(axis=1))
        total_dist += dists.mean()

    return total_dist / N


# ===================================================================
# Method runners
# ===================================================================

# Map method names to baseline arrangement functions
_BASELINE_METHODS = {
    "B0": "random",
    "B1": "pca",
    "B2": "hclust",
    "B3a": "tsne",
    "B3b": "umap",
    "B4": "igtd",
}

ALL_METHODS = ["B0", "B1", "B2", "B3a", "B3b", "B4", "B5"]


def _get_train_data_numpy(data: dict) -> np.ndarray:
    """Extract the raw numpy training matrix from data loaders.

    The data loaders wrap scaled numpy arrays in TensorDatasets.
    We recover the underlying tensor from the first element of the dataset.
    """
    ds = data["train_loader"].dataset
    # TensorDataset stores tensors in .tensors
    return ds.tensors[0].numpy()


def _compute_baseline_arrangement(
    method: str,
    X_train: np.ndarray,
    grid_H: int,
    grid_W: int,
    seed: int = 42,
) -> np.ndarray:
    """Compute a fixed arrangement for the given baseline method.

    Args:
        method: One of B0, B1, B2, B3a, B3b, B4.
        X_train: [n_cells, N] training data.
        grid_H: Grid height.
        grid_W: Grid width.
        seed: Random seed.

    Returns:
        perm: [N] integer array.
    """
    N = X_train.shape[1]
    print(f"  Computing arrangement for {method} (N={N}, grid={grid_H}x{grid_W}) ...")
    t0 = time.time()

    if method == "B0":
        perm = random_arrangement(N, seed=seed)
    elif method == "B1":
        perm = pca_arrangement(X_train, grid_H, grid_W)
    elif method == "B2":
        perm = correlation_hclust_arrangement(X_train, grid_H, grid_W)
    elif method == "B3a":
        perm = tsne_arrangement(X_train, grid_H, grid_W, seed=seed)
    elif method == "B3b":
        perm = umap_arrangement(X_train, grid_H, grid_W, seed=seed)
    elif method == "B4":
        perm = igtd_arrangement(X_train, grid_H, grid_W, seed=seed)
    else:
        raise ValueError(f"Unknown baseline method: {method}")

    elapsed = time.time() - t0
    print(f"  Arrangement computed in {elapsed:.1f}s")
    return perm


def run_single_method(
    method_name: str,
    data: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> Dict[str, object]:
    """Run a single method: compute arrangement -> train -> evaluate -> save.

    For B0 (random), runs over ``n_seeds=5`` seeds and aggregates.

    Args:
        method_name: One of B0..B5.
        data: Dict returned by load_pbmc3k / load_mini_tms.
        args: Parsed CLI arguments.
        device: Torch device.

    Returns:
        Dictionary of metrics.
    """
    N = data["n_features"]
    grid_H, grid_W = choose_grid_size(N)
    X_train = _get_train_data_numpy(data)
    train_loader = data["train_loader"]
    test_loader = data["test_loader"]

    output_dir = Path(args.output_dir) / args.dataset / method_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"  Method: {method_name}")
    print(f"  Dataset: {args.dataset}")
    print(f"  N={N}, grid={grid_H}x{grid_W}, latent_dim={args.latent_dim}")
    print(f"{'=' * 60}")

    # ------------------------------------------------------------------
    # B5: Sinkhorn learnable arrangement
    # ------------------------------------------------------------------
    if method_name == "B5":
        return _run_sinkhorn(data, args, device, output_dir, grid_H, grid_W)

    # ------------------------------------------------------------------
    # B0: Random -- run multiple seeds
    # ------------------------------------------------------------------
    if method_name == "B0":
        n_b0_seeds = 5
        all_metrics: List[Dict[str, object]] = []
        all_histories: List[list] = []

        for s in range(n_b0_seeds):
            seed_s = args.seed + s
            print(f"\n  --- B0 seed {s + 1}/{n_b0_seeds} (seed={seed_s}) ---")
            perm = random_arrangement(N, seed=seed_s)
            model = FixedArrangementVAE(
                N=N, perm=perm, grid_H=grid_H, grid_W=grid_W,
                latent_dim=args.latent_dim,
                decoder_activation=args.decoder_activation,
                base_channels=getattr(args, 'base_channels', 32),
            ).to(device)

            history = train_fixed_vae(
                model, train_loader, device,
                num_epochs=args.epochs, lr=args.lr, beta=args.beta,
            )
            metrics = evaluate_fixed_vae(model, test_loader, device)
            metrics["feature_proximity"] = compute_feature_proximity(
                X_train, perm, grid_H, grid_W, k=10
            )
            all_metrics.append(metrics)
            all_histories.append(history)

            # Save per-seed model
            torch.save(
                model.state_dict(),
                str(output_dir / f"model_seed{seed_s}.pt"),
            )

        # Aggregate metrics across seeds
        agg = _aggregate_metrics(all_metrics)
        _save_results(output_dir, agg, all_histories[-1])
        return agg

    # ------------------------------------------------------------------
    # B1--B4: Fixed arrangement (single run)
    # ------------------------------------------------------------------
    perm = _compute_baseline_arrangement(
        method_name, X_train, grid_H, grid_W, seed=args.seed
    )
    model = FixedArrangementVAE(
        N=N, perm=perm, grid_H=grid_H, grid_W=grid_W,
        latent_dim=args.latent_dim,
        decoder_activation=args.decoder_activation,
        base_channels=getattr(args, 'base_channels', 32),
    ).to(device)

    history = train_fixed_vae(
        model, train_loader, device,
        num_epochs=args.epochs, lr=args.lr, beta=args.beta,
    )
    metrics = evaluate_fixed_vae(model, test_loader, device)
    metrics["feature_proximity"] = compute_feature_proximity(
        X_train, perm, grid_H, grid_W, k=10
    )

    # Save
    torch.save(model.state_dict(), str(output_dir / "model.pt"))
    np.save(str(output_dir / "perm.npy"), perm)
    _save_results(output_dir, metrics, history)

    return metrics


def _run_sinkhorn(
    data: dict,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
    grid_H: int,
    grid_W: int,
) -> Dict[str, object]:
    """Run B5 (Sinkhorn learnable arrangement).

    Sets up separate learning rates for arrangement vs VAE parameters
    (v1.1 perm_lr_factor) and delegates to ``train_sinkhorn_vae``.
    """
    N = data["n_features"]
    X_train = _get_train_data_numpy(data)
    train_loader = data["train_loader"]
    test_loader = data["test_loader"]

    model = SinkhornVAE(
        N=N,
        d=args.embed_dim,
        latent_dim=args.latent_dim,
        num_sinkhorn_iters=args.num_sinkhorn_iters,
        decoder_activation=args.decoder_activation,
        normalize_embeddings=getattr(args, 'normalize_embeddings', False),
        affinity_scale=getattr(args, 'affinity_scale', None),
        base_channels=getattr(args, 'base_channels', 32),
    ).to(device)

    # Optional spectral initialization from correlation matrix
    if not getattr(args, 'no_spectral_init', False):
        corr = np.corrcoef(X_train.T)
        corr = np.clip(corr, -1.0, 1.0)
        corr_tensor = torch.from_numpy(corr).float().to(device)
        model.init_from_correlation(corr_tensor)
        print("  [B5] Spectral initialization applied.")
    else:
        init_scale = getattr(args, 'embed_init_scale', 0.01)
        with torch.no_grad():
            model.feature_embed.data.normal_(0, init_scale)
            model.grid_embed.data.normal_(0, init_scale)
        print(f"  [B5] Random initialization (scale={init_scale}).")

    # Separate learning rates: arrangement params slower (v1.1)
    arrangement_params = [model.feature_embed, model.grid_embed]
    arrangement_param_ids = {id(p) for p in arrangement_params}
    vae_params = [
        p for p in model.parameters() if id(p) not in arrangement_param_ids
    ]
    optimizer = torch.optim.Adam([
        {"params": arrangement_params, "lr": args.lr * args.perm_lr_factor},
        {"params": vae_params, "lr": args.lr},
    ])
    print(
        f"  [B5] Optimizer: arrangement lr={args.lr * args.perm_lr_factor:.6f}, "
        f"VAE lr={args.lr:.6f}"
    )

    # Train
    history = train_sinkhorn_vae(
        model=model,
        dataloader=train_loader,
        device=device,
        num_epochs=args.epochs,
        lr=args.lr,
        beta=args.beta,
        lam=args.lam,
        tau_init=args.tau_init,
        tau_min=args.tau_min,
        tau_decay=args.tau_decay,
        use_gumbel=args.use_gumbel,
        lam_schedule=args.lam_schedule,
        lam_max=args.lam_max,
        optimizer=optimizer,
    )

    # Evaluate
    metrics_sinkhorn = evaluate(model, test_loader, device)

    # Extract hardened permutation for feature proximity metric
    perm_order = model.get_feature_order()  # [N] hard assignment
    metrics: Dict[str, object] = {
        "mse": metrics_sinkhorn["mse"],
        "mae": metrics_sinkhorn["mae"],
        "perm_sparsity": metrics_sinkhorn["perm_sparsity"],
        "perm_row_entropy": metrics_sinkhorn["perm_row_entropy"],
        "mean_r2": metrics_sinkhorn["per_gene_r2"].mean().item(),
        "per_gene_r2": metrics_sinkhorn["per_gene_r2"].cpu().numpy().tolist(),
        "feature_proximity": compute_feature_proximity(
            X_train, perm_order, grid_H, grid_W, k=10
        ),
    }

    # Save
    torch.save(model.state_dict(), str(output_dir / "model.pt"))
    np.save(str(output_dir / "perm.npy"), perm_order)
    _save_results(output_dir, metrics, history)

    return metrics


# ===================================================================
# Result aggregation and I/O
# ===================================================================


def _aggregate_metrics(all_metrics: List[Dict[str, object]]) -> Dict[str, object]:
    """Aggregate metrics from multiple runs (e.g. B0 multi-seed).

    Computes mean and std for scalar metrics.
    """
    agg: Dict[str, object] = {}
    # Collect scalar keys
    scalar_keys = [
        k for k in all_metrics[0]
        if isinstance(all_metrics[0][k], (int, float, np.floating))
    ]
    for k in scalar_keys:
        vals = [float(m[k]) for m in all_metrics]
        agg[f"{k}_mean"] = float(np.mean(vals))
        agg[f"{k}_std"] = float(np.std(vals))
        agg[f"{k}_all"] = vals
    return agg


def _save_results(
    output_dir: Path,
    metrics: Dict[str, object],
    history: list,
) -> None:
    """Save metrics and training history to JSON files."""
    # Convert any numpy types for JSON serialization
    def _to_serializable(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.cpu().numpy().tolist()
        return obj

    metrics_clean = {k: _to_serializable(v) for k, v in metrics.items()}
    with open(str(output_dir / "metrics.json"), "w") as f:
        json.dump(metrics_clean, f, indent=2)

    with open(str(output_dir / "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"  Results saved to {output_dir}/")


# ===================================================================
# Main
# ===================================================================


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Experiment runner for feature arrangement comparison.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Dataset
    parser.add_argument(
        "--dataset",
        choices=["pbmc3k", "mini_tms"],
        default="pbmc3k",
        help="Dataset to use.",
    )

    # Method
    parser.add_argument(
        "--method",
        choices=["B0", "B1", "B2", "B3a", "B3b", "B4", "B5", "all"],
        default="all",
        help="Arrangement method to run.",
    )

    # Training
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs.")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate.")
    parser.add_argument("--latent_dim", type=int, default=32, help="VAE latent dim.")
    parser.add_argument(
        "--embed_dim", type=int, default=64,
        help="Embedding dimension for B5 feature/grid embeddings.",
    )
    parser.add_argument("--beta", type=float, default=1.0, help="KL weight.")

    # Permutation (B5)
    parser.add_argument(
        "--lam", type=float, default=0.01,
        help="Permutation entropy weight (B5).",
    )
    parser.add_argument(
        "--tau_init", type=float, default=1.0,
        help="Initial Sinkhorn temperature.",
    )
    parser.add_argument(
        "--tau_min", type=float, default=0.1,
        help="Minimum Sinkhorn temperature.",
    )
    parser.add_argument(
        "--tau_decay", type=float, default=0.995,
        help="Temperature decay factor per epoch.",
    )
    parser.add_argument(
        "--use_gumbel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use Gumbel noise in Sinkhorn (B5).",
    )
    parser.add_argument(
        "--lam_schedule",
        choices=["none", "tau_linear"],
        default="tau_linear",
        help="Lambda schedule for permutation entropy.",
    )
    parser.add_argument(
        "--lam_max", type=float, default=0.05,
        help="Maximum lambda for schedule.",
    )
    parser.add_argument(
        "--num_sinkhorn_iters", type=int, default=10,
        help="Number of Sinkhorn iterations.",
    )
    parser.add_argument(
        "--perm_lr_factor", type=float, default=0.333,
        help="Learning rate multiplier for arrangement params (v1.1).",
    )
    parser.add_argument(
        "--affinity_scale", type=float, default=None,
        help="Affinity matrix scale factor (default: 1/sqrt(d)). Set to 1.0 for raw dot products.",
    )

    # Data
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--n_top_genes", type=int, default=2000,
        help="Number of highly-variable genes.",
    )

    # Output
    parser.add_argument(
        "--output_dir", type=str, default="results/",
        help="Root directory for output files.",
    )

    # Device
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device ('auto', 'cuda', 'cpu').",
    )

    # Decoder
    parser.add_argument(
        "--decoder_activation",
        choices=["sigmoid", "identity"],
        default="sigmoid",
        help="Decoder output activation.",
    )

    # Embedding normalization
    parser.add_argument(
        "--normalize_embeddings",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="L2-normalize embedding rows before computing affinity.",
    )

    # Skip spectral init
    parser.add_argument(
        "--no_spectral_init",
        action="store_true",
        default=False,
        help="Skip spectral initialization (use random init for embeddings).",
    )
    parser.add_argument(
        "--embed_init_scale", type=float, default=0.01,
        help="Init scale for random embeddings (when --no_spectral_init).",
    )
    parser.add_argument(
        "--base_channels", type=int, default=32,
        help="Base channel count for Conv-VAE encoder/decoder. "
             "Channels double per layer: [1, base, base*2, base*4, base*8]. "
             "Default 32 gives [1, 32, 64, 128, 256].",
    )

    return parser


def main() -> None:
    """Entry point: parse args, load data, run methods, save summary."""
    parser = build_parser()
    args = parser.parse_args()

    # ---- Reproducibility ----
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ---- Device ----
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # ---- Normalise lam_schedule ----
    if args.lam_schedule == "none":
        args.lam_schedule = None

    # ---- Load data ----
    print(f"\nLoading dataset: {args.dataset} ...")
    if args.dataset == "pbmc3k":
        data = load_pbmc3k(
            n_top_genes=args.n_top_genes,
            seed=args.seed,
            batch_size=args.batch_size,
        )
    elif args.dataset == "mini_tms":
        data = load_mini_tms(
            n_top_genes=args.n_top_genes,
            seed=args.seed,
            batch_size=args.batch_size,
        )
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    # ---- Determine methods to run ----
    if args.method == "all":
        methods = ALL_METHODS
    else:
        methods = [args.method]

    # ---- Run ----
    summary: Dict[str, object] = {
        "dataset": args.dataset,
        "args": vars(args),
        "methods": {},
    }

    for method_name in methods:
        t0 = time.time()
        metrics = run_single_method(method_name, data, args, device)
        elapsed = time.time() - t0

        # Store scalar summary (exclude large per-gene lists)
        scalar_metrics = {
            k: v for k, v in metrics.items()
            if not isinstance(v, (list, np.ndarray, torch.Tensor))
        }
        scalar_metrics["wall_time_sec"] = elapsed
        summary["methods"][method_name] = scalar_metrics

        print(f"\n  {method_name} complete ({elapsed:.1f}s)")
        for k, v in scalar_metrics.items():
            if isinstance(v, float):
                print(f"    {k}: {v:.6f}")

    # ---- Save overall summary ----
    summary_dir = Path(args.output_dir) / args.dataset
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_path = summary_dir / "summary.json"

    def _default_serializer(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.cpu().numpy().tolist()
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

    with open(str(summary_path), "w") as f:
        json.dump(summary, f, indent=2, default=_default_serializer)

    print(f"\n{'=' * 60}")
    print(f"  Summary saved to {summary_path}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
