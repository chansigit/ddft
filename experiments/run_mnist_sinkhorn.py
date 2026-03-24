#!/usr/bin/env python
"""MNIST Sinkhorn Oracle: Can SinkhornVAE learn to un-scramble MNIST pixels?

Ground truth is known: MNIST has a natural 28×28 pixel arrangement with strong
spatial locality. We scramble the 784 pixels with a fixed random permutation,
then ask SinkhornVAE to learn a permutation P that recovers a useful 2D layout.

Success criteria:
  1. Learned P recovers human-readable digit shapes (visualized)
  2. Low reconstruction MSE on test set
  3. Good latent space structure (silhouette, ARI on digit labels)
  4. Learned arrangement correlates with ground truth pixel positions

Conditions:
| Condition       | Model      | What it tests                              |
|-----------------|------------|--------------------------------------------|
| Sinkhorn        | SinkhornVAE| Can it learn to un-scramble the pixels?     |
| Conv-Ordered    | ConvVAE    | Upper bound: Conv with correct arrangement |
| Conv-Scrambled  | ConvVAE    | Lower bound: Conv with wrong arrangement   |
| MLP             | MLPVAE     | Arrangement-agnostic baseline              |

Loss: BCE (sum per sample, mean over batch) + beta * KL (with free bits).
Sinkhorn condition: additionally + lam * perm_entropy.

Tensor shape ledger (SinkhornVAE on MNIST, N=784, grid=32×32=1024, K=32):
    x          : [B, 784]
    P          : [784, 784]  (doubly-stochastic from Sinkhorn)
    x_perm     : [B, 784]   = x @ P
    x_padded   : [B, 1024]  (zero-pad to 32×32)
    I          : [B, 1, 32, 32]
    mu/log_var : [B, 32]
    I_hat      : [B, 1, 32, 32]

Note: choose_grid_size(784, align_to=16) → 48×48=2304. We override to use
align_to=4 → 28×28=784 (perfect fit, no padding) for cleaner visualization.

Visualizations:
    - sinkhorn_rearranged.png: Show what I_soft looks like (do digits emerge?)
    - reconstruction_comparison.png: Compare reconstructions across conditions
    - learned_arrangement.png: Heatmap of where each pixel gets placed
    - metrics_comparison.png: Bar chart of all metrics

Usage:
    python experiments/run_mnist_sinkhorn.py --epochs 100
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.sinkhorn_vae import EPSILON, SinkhornVAE


# ===================================================================
# Conv-VAE and MLP-VAE (same as run_mnist_oracle.py)
# ===================================================================


class ConvVAE(nn.Module):
    """Conv-VAE for 28×28 single-channel images."""

    def __init__(self, latent_dim: int = 32, bc: int = 32) -> None:
        super().__init__()
        self.bc = bc
        flat_dim = bc * 2 * 7 * 7

        self.enc = nn.Sequential(
            nn.Conv2d(1, bc, 3, stride=2, padding=1),
            nn.BatchNorm2d(bc),
            nn.ReLU(),
            nn.Conv2d(bc, bc * 2, 3, stride=2, padding=1),
            nn.BatchNorm2d(bc * 2),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

        self.fc_dec = nn.Linear(latent_dim, flat_dim)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(bc * 2, bc, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(bc),
            nn.ReLU(),
            nn.ConvTranspose2d(bc, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )
        n_params = sum(p.numel() for p in self.parameters())
        print(f"ConvVAE: bc={bc}, latent={latent_dim}, params={n_params:,}")

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(-1, self.bc * 2, 7, 7)
        return self.dec(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decode(z), mu, logvar


class MLPVAE(nn.Module):
    """MLP-VAE for flat input (no spatial assumption)."""

    def __init__(self, N: int = 784, latent_dim: int = 32) -> None:
        super().__init__()
        self.N = N
        self.encoder = nn.Sequential(
            nn.Linear(N, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU()
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, N), nn.Sigmoid(),
        )
        n_params = sum(p.numel() for p in self.parameters())
        print(f"MLPVAE: N={N}, latent={latent_dim}, params={n_params:,}")

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decoder(z), mu, logvar


# ===================================================================
# Training functions
# ===================================================================


def train_conv_vae(
    model: ConvVAE,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float = 1e-3,
    beta: float = 1.0,
    beta_warmup: int = 10,
    free_bits: float = 0.25,
) -> None:
    """Train Conv-VAE with BCE loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        b = min(beta * (epoch + 1) / beta_warmup, beta) if beta_warmup > 0 else beta
        epoch_loss = 0.0
        n_batches = 0
        for (x,) in train_loader:
            x = x.to(device)
            x_hat, mu, logvar = model(x)
            recon = F.binary_cross_entropy(x_hat, x, reduction="none").sum(dim=(1, 2, 3)).mean()
            kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl = kl_per_dim.sum(dim=1).mean()
            loss = recon + b * kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  epoch {epoch+1:3d}/{epochs}  loss={epoch_loss/n_batches:.4f}")


def train_mlp_vae(
    model: MLPVAE,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float = 1e-3,
    beta: float = 1.0,
    beta_warmup: int = 10,
    free_bits: float = 0.25,
) -> None:
    """Train MLP-VAE with BCE loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        b = min(beta * (epoch + 1) / beta_warmup, beta) if beta_warmup > 0 else beta
        epoch_loss = 0.0
        n_batches = 0
        for (x,) in train_loader:
            x_flat = x.to(device).view(x.size(0), -1)
            x_hat, mu, logvar = model(x_flat)
            recon = F.binary_cross_entropy(x_hat, x_flat, reduction="none").sum(dim=1).mean()
            kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl = kl_per_dim.sum(dim=1).mean()
            loss = recon + b * kl
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1
        if (epoch + 1) % 20 == 0 or epoch == 0:
            print(f"  epoch {epoch+1:3d}/{epochs}  loss={epoch_loss/n_batches:.4f}")


def train_sinkhorn_vae_bce(
    model: SinkhornVAE,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float = 1e-3,
    beta: float = 1.0,
    beta_warmup: int = 10,
    free_bits: float = 0.25,
    lam: float = 0.05,
    tau_init: float = 1.0,
    tau_min: float = 0.1,
    tau_decay: float = 0.98,
    use_gumbel: bool = True,
    embed_init_scale: float = 1.0,
) -> None:
    """Train SinkhornVAE with BCE loss + KL (free bits) + perm entropy.

    Key difference from compute_loss in sinkhorn_vae.py:
    uses BCE instead of MSE for reconstruction (MNIST pixels ∈ [0,1]).

    Loss = BCE_recon + beta * KL + lam_t * perm_entropy
    where lam_t follows tau-linear schedule.
    """
    # Re-initialize embeddings with larger scale
    with torch.no_grad():
        model.feature_embed.copy_(torch.randn_like(model.feature_embed) * embed_init_scale)
        model.grid_embed.copy_(torch.randn_like(model.grid_embed) * embed_init_scale)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()

    tau = tau_init

    for epoch in range(epochs):
        b = min(beta * (epoch + 1) / beta_warmup, beta) if beta_warmup > 0 else beta
        # Lambda schedule: tau-linear (lam increases as tau decreases)
        lam_t = lam * (1.0 - (tau - tau_min) / (tau_init - tau_min + 1e-8))
        lam_t = max(0.0, lam_t)

        epoch_recon = 0.0
        epoch_kl = 0.0
        epoch_perm = 0.0
        n_batches = 0

        for (x,) in train_loader:
            x_flat = x.to(device).view(x.size(0), -1)  # [B, 784]

            I, I_hat, mu, logvar, P = model(x_flat, tau=tau, use_gumbel=use_gumbel)

            # BCE reconstruction on valid pixels (using mask)
            # I and I_hat are [B, 1, H, W], mask is [1, 1, H, W]
            # For BCE we need to clamp I_hat to avoid log(0)
            I_hat_clamped = I_hat.clamp(1e-7, 1 - 1e-7)
            bce_per_pixel = -(I * torch.log(I_hat_clamped) + (1 - I) * torch.log(1 - I_hat_clamped))
            recon = (bce_per_pixel * model.recon_mask).sum(dim=(1, 2, 3)).mean()

            # KL with free bits
            kl_per_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl = kl_per_dim.sum(dim=1).mean()

            # Permutation entropy regularization
            perm_reg = -(P * torch.log(P + EPSILON)).sum() / P.shape[0]

            loss = recon + b * kl + lam_t * perm_reg

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_recon += recon.item()
            epoch_kl += kl.item()
            epoch_perm += perm_reg.item()
            n_batches += 1

        # Anneal tau
        tau = max(tau_min, tau * tau_decay)

        if (epoch + 1) % 20 == 0 or epoch == 0:
            # Check P sparsity
            with torch.no_grad():
                M = model.compute_affinity()
                P_eval = model.sinkhorn(M, tau, model.num_sinkhorn_iters, use_gumbel=False)
                sparsity = float((P_eval.max(dim=1).values > 0.9).float().mean())

            print(
                f"  epoch {epoch+1:3d}/{epochs}  "
                f"recon={epoch_recon/n_batches:.2f}  "
                f"kl={epoch_kl/n_batches:.2f}  "
                f"perm={epoch_perm/n_batches:.2f}  "
                f"tau={tau:.4f}  lam_t={lam_t:.4f}  "
                f"sparsity={sparsity:.3f}"
            )


# ===================================================================
# Evaluation
# ===================================================================


def evaluate_recon_bce(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    model_type: str,  # "conv", "mlp", or "sinkhorn"
    tau: float = 0.1,
) -> Dict[str, float]:
    """Compute BCE/pixel and MSE/pixel on test set."""
    model.eval()
    total_bce = 0.0
    total_mse = 0.0
    n = 0

    with torch.no_grad():
        for (x,) in test_loader:
            x = x.to(device)
            if model_type == "conv":
                x_hat, _, _ = model(x)
                bce = F.binary_cross_entropy(x_hat, x, reduction="none").sum().item()
                mse = (x_hat - x).pow(2).sum().item()
            elif model_type == "mlp":
                x_flat = x.view(x.size(0), -1)
                x_hat, _, _ = model(x_flat)
                bce = F.binary_cross_entropy(x_hat, x_flat, reduction="none").sum().item()
                mse = (x_hat - x_flat).pow(2).sum().item()
            elif model_type == "sinkhorn":
                x_flat = x.view(x.size(0), -1)
                I, I_hat, _, _, P = model(x_flat, tau=tau, use_gumbel=False)
                # Reconstruction in permuted space — evaluate on valid pixels
                mask = model.recon_mask
                I_hat_clamped = I_hat.clamp(1e-7, 1 - 1e-7)
                bce_map = -(I * torch.log(I_hat_clamped) + (1 - I) * torch.log(1 - I_hat_clamped))
                bce = (bce_map * mask).sum().item()
                mse = ((I_hat - I).pow(2) * mask).sum().item()
            else:
                raise ValueError(f"Unknown model_type: {model_type}")
            n += x.size(0)

    return {
        "bce_per_pixel": total_bce / (n * 784) if model_type != "sinkhorn" else bce / (n * 784),
        "mse_per_pixel": total_mse / (n * 784) if model_type != "sinkhorn" else mse / (n * 784),
    }


def evaluate_recon_bce_correct(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    model_type: str,
    tau: float = 0.1,
) -> Dict[str, float]:
    """Correct version that accumulates across batches."""
    model.eval()
    total_bce = 0.0
    total_mse = 0.0
    n = 0

    with torch.no_grad():
        for (x,) in test_loader:
            x = x.to(device)
            B = x.size(0)
            if model_type == "conv":
                x_hat, _, _ = model(x)
                total_bce += F.binary_cross_entropy(x_hat, x, reduction="none").sum().item()
                total_mse += (x_hat - x).pow(2).sum().item()
            elif model_type == "mlp":
                x_flat = x.view(B, -1)
                x_hat, _, _ = model(x_flat)
                total_bce += F.binary_cross_entropy(x_hat, x_flat, reduction="none").sum().item()
                total_mse += (x_hat - x_flat).pow(2).sum().item()
            elif model_type == "sinkhorn":
                x_flat = x.view(B, -1)
                I, I_hat, _, _, P = model(x_flat, tau=tau, use_gumbel=False)
                mask = model.recon_mask
                I_hat_c = I_hat.clamp(1e-7, 1 - 1e-7)
                bce_map = -(I * torch.log(I_hat_c) + (1 - I) * torch.log(1 - I_hat_c))
                total_bce += (bce_map * mask).sum().item()
                total_mse += ((I_hat - I).pow(2) * mask).sum().item()
            n += B

    return {
        "bce_per_pixel": total_bce / (n * 784),
        "mse_per_pixel": total_mse / (n * 784),
    }


def evaluate_latent(
    model: nn.Module,
    data_loader: DataLoader,
    labels: np.ndarray,
    device: torch.device,
    model_type: str,
    tau: float = 0.1,
) -> Dict[str, float]:
    """Compute latent quality: active dims, silhouette, ARI."""
    model.eval()
    mus = []
    with torch.no_grad():
        for (x,) in data_loader:
            x = x.to(device)
            if model_type == "conv":
                mu, _ = model.encode(x)
            elif model_type == "mlp":
                mu, _ = model.encode(x.view(x.size(0), -1))
            elif model_type == "sinkhorn":
                x_flat = x.view(x.size(0), -1)
                I, _, mu, _, P = model(x_flat, tau=tau, use_gumbel=False)
                # mu already extracted
            mus.append(mu.cpu())

    mu_all = torch.cat(mus, dim=0).numpy()
    active = int((mu_all.var(axis=0) > 0.01).sum())

    n_sample = min(10000, len(labels))
    if n_sample < len(labels):
        idx = np.random.RandomState(42).choice(len(labels), n_sample, replace=False)
        mu_sub, y_sub = mu_all[idx], labels[idx]
    else:
        mu_sub, y_sub = mu_all, labels

    try:
        sil = float(silhouette_score(mu_sub, y_sub))
    except Exception:
        sil = float("nan")

    n_clusters = len(np.unique(labels))
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    pred = km.fit_predict(mu_sub)
    ari = float(adjusted_rand_score(y_sub, pred))

    return {"active_dims": active, "silhouette": sil, "ari": ari}


# ===================================================================
# Visualization
# ===================================================================


def plot_sinkhorn_rearranged(
    model: SinkhornVAE,
    test_images: torch.Tensor,
    scramble_perm: np.ndarray,
    device: torch.device,
    save_path: str,
    tau: float = 0.1,
    n_samples: int = 10,
) -> None:
    """Visualize what the SinkhornVAE arrangement looks like.

    Rows:
    1. Original MNIST digits (ground truth)
    2. Scrambled input (what the algorithm receives)
    3. I_soft = x_scrambled @ P_soft → reshaped to grid (learned arrangement)
    4. I_hard = x_scrambled @ P_hard → reshaped to grid (hardened arrangement)
    5. Reconstruction I_hat from the VAE
    6. Reconstruction mapped back to original pixel space (un-permuted)
    """
    model.eval()
    inv_scramble = np.argsort(scramble_perm)
    H, W = model.H, model.W
    N = model.N

    with torch.no_grad():
        x_orig = test_images  # [n, 1, 28, 28] — original images
        x_scrambled = x_orig.view(-1, 784)[:, scramble_perm]  # [n, 784]
        x_scrambled_dev = x_scrambled.to(device)

        # Forward through Sinkhorn
        I_soft, I_hat, mu, logvar, P_soft = model(x_scrambled_dev, tau=tau, use_gumbel=False)

        # Hard permutation
        feature_order = model.get_feature_order()  # col_ind from Hungarian
        P_hard_np = np.zeros((N, N))
        P_hard_np[np.arange(N), feature_order] = 1.0
        P_hard = torch.tensor(P_hard_np, dtype=torch.float32, device=device)
        x_hard_perm = x_scrambled_dev @ P_hard  # [n, N]
        if N < H * W:
            x_hard_perm = F.pad(x_hard_perm, (0, H * W - N))
        I_hard = x_hard_perm.view(-1, 1, H, W)

        # Reconstruction un-permuted back to original pixel space
        # I_hat is in grid space. To un-permute: take valid pixels, apply P^{-1}, then P_scramble^{-1}
        I_hat_flat = I_hat[:, 0, :, :].reshape(-1, H * W)[:, :N]  # [n, N]
        # P maps scrambled features → grid positions.
        # To go back: grid → scrambled features: multiply by P^T (since P is ~permutation)
        # Then scrambled → original: apply inv_scramble
        x_hat_scrambled = I_hat_flat @ P_hard.T  # [n, N] back to scrambled space
        x_hat_original = x_hat_scrambled[:, inv_scramble]  # [n, 784] back to original pixel order

    n_rows = 6
    fig, axes = plt.subplots(n_rows, n_samples, figsize=(n_samples * 1.6, n_rows * 1.6))

    row_labels = [
        "Original",
        "Scrambled\n(input)",
        "I_soft\n(learned\narrangement)",
        "I_hard\n(hardened)",
        "Reconstruction\n(grid space)",
        "Recon→original\npixel order",
    ]

    for row in range(n_rows):
        for col in range(n_samples):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=7, rotation=0, ha="right", va="center")

    for i in range(n_samples):
        # Row 0: original
        axes[0, i].imshow(x_orig[i, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        # Row 1: scrambled
        axes[1, i].imshow(x_scrambled[i].view(28, 28).numpy(), cmap="gray", vmin=0, vmax=1)
        # Row 2: I_soft (learned arrangement)
        axes[2, i].imshow(I_soft[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        # Row 3: I_hard
        axes[3, i].imshow(I_hard[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        # Row 4: reconstruction in grid space
        axes[4, i].imshow(I_hat[i, 0].cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        # Row 5: reconstruction un-permuted to original pixel order
        axes[5, i].imshow(x_hat_original[i].cpu().view(28, 28).numpy(), cmap="gray", vmin=0, vmax=1)

    plt.suptitle("SinkhornVAE: Can it learn to un-scramble MNIST pixels?", fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


def plot_arrangement_heatmap(
    model: SinkhornVAE,
    scramble_perm: np.ndarray,
    save_path: str,
) -> None:
    """Visualize the learned pixel arrangement as a heatmap.

    Shows where each original pixel position ends up on the learned grid.
    If arrangement is recovered, nearby original pixels should be nearby on grid.
    """
    model.eval()
    N = model.N
    H, W = model.H, model.W
    inv_scramble = np.argsort(scramble_perm)

    with torch.no_grad():
        feature_order = model.get_feature_order()  # scrambled_feature_i → grid_position_j

    # Compose: original pixel → scrambled position → grid position
    # scramble_perm[orig_i] = scrambled_j
    # feature_order[scrambled_j] = grid_pos_k
    # So: orig_i → grid_pos = feature_order[scramble_perm[orig_i]]
    orig_to_grid = feature_order[scramble_perm]  # [784]

    # For each original pixel (r_orig, c_orig), find grid position (r_grid, c_grid)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 1: Grid position of each original pixel (colored by original row)
    grid_rows = orig_to_grid // W
    grid_cols = orig_to_grid % W
    orig_rows = np.arange(784) // 28
    orig_cols = np.arange(784) % 28

    sc = axes[0].scatter(grid_cols, grid_rows, c=orig_rows, cmap="viridis", s=2, alpha=0.7)
    axes[0].set_title("Grid position colored by\noriginal pixel row")
    axes[0].set_xlabel("Grid column")
    axes[0].set_ylabel("Grid row")
    axes[0].invert_yaxis()
    axes[0].set_aspect("equal")
    plt.colorbar(sc, ax=axes[0], label="Original row")

    # Panel 2: Same but colored by original column
    sc2 = axes[1].scatter(grid_cols, grid_rows, c=orig_cols, cmap="plasma", s=2, alpha=0.7)
    axes[1].set_title("Grid position colored by\noriginal pixel column")
    axes[1].set_xlabel("Grid column")
    axes[1].set_ylabel("Grid row")
    axes[1].invert_yaxis()
    axes[1].set_aspect("equal")
    plt.colorbar(sc2, ax=axes[1], label="Original column")

    # Panel 3: Correlation between original position and grid position
    # If arrangement is recovered, there should be strong correlation
    from scipy.stats import spearmanr
    corr_row, p_row = spearmanr(orig_rows, grid_rows)
    corr_col, p_col = spearmanr(orig_cols, grid_cols)

    axes[2].bar(["Row↔Row", "Col↔Col"], [abs(corr_row), abs(corr_col)],
                color=["#2ecc71", "#3498db"])
    axes[2].set_title(f"Position correlation\n|ρ_row|={abs(corr_row):.3f}, |ρ_col|={abs(corr_col):.3f}")
    axes[2].set_ylabel("|Spearman ρ|")
    axes[2].set_ylim(0, 1)

    plt.suptitle("Learned Arrangement Analysis", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


def plot_comparison_grid(
    test_images: torch.Tensor,
    reconstructions: Dict[str, np.ndarray],
    save_path: str,
    n_samples: int = 10,
) -> None:
    """Compare reconstructions across all conditions."""
    conditions = list(reconstructions.keys())
    n_rows = 1 + len(conditions)

    fig, axes = plt.subplots(n_rows, n_samples, figsize=(n_samples * 1.6, n_rows * 1.6))

    # Row 0: original
    for i in range(n_samples):
        axes[0, i].imshow(test_images[i, 0].numpy(), cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_xticks([])
        axes[0, i].set_yticks([])
    axes[0, 0].set_ylabel("Original", fontsize=8, rotation=0, ha="right", va="center")

    # Remaining rows: each condition's reconstruction (in original pixel space)
    for r, cond in enumerate(conditions, 1):
        for i in range(n_samples):
            axes[r, i].imshow(reconstructions[cond][i].reshape(28, 28), cmap="gray", vmin=0, vmax=1)
            axes[r, i].set_xticks([])
            axes[r, i].set_yticks([])
        axes[r, 0].set_ylabel(cond, fontsize=8, rotation=0, ha="right", va="center")

    plt.suptitle("Reconstruction Comparison (original pixel space)", fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


def plot_metrics(results: Dict[str, Dict], save_path: str) -> None:
    """Bar chart comparing metrics across conditions."""
    conditions = list(results.keys())
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    colors = {"Conv-Ordered": "#2ecc71", "Conv-Scrambled": "#e74c3c",
              "MLP": "#3498db", "Sinkhorn": "#9b59b6"}
    cols = [colors.get(c, "#95a5a6") for c in conditions]

    for ax, (metric, label) in zip(axes, [
        ("bce_per_pixel", "BCE / pixel"),
        ("mse_per_pixel", "MSE / pixel"),
        ("silhouette", "Silhouette"),
        ("ari", "ARI"),
    ]):
        vals = [results[c].get(metric, 0) for c in conditions]
        bars = ax.bar(conditions, vals, color=cols)
        ax.set_title(label)
        for bar, v in zip(bars, vals):
            fmt = f"{v:.4f}" if "bce" in metric or "mse" in metric else f"{v:.3f}"
            ax.text(bar.get_x() + bar.get_width() / 2, v, fmt,
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
        ax.tick_params(axis="x", rotation=30)

    plt.suptitle("MNIST Sinkhorn Oracle: Metrics", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {save_path}")


# ===================================================================
# Main
# ===================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST Sinkhorn Oracle")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--beta-warmup", type=int, default=10)
    parser.add_argument("--free-bits", type=float, default=0.25)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--bc", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="./data")
    # Sinkhorn-specific
    parser.add_argument("--tau-init", type=float, default=1.0)
    parser.add_argument("--tau-min", type=float, default=0.1)
    parser.add_argument("--tau-decay", type=float, default=0.98)
    parser.add_argument("--lam", type=float, default=0.05)
    parser.add_argument("--embed-dim", type=int, default=64)
    parser.add_argument("--embed-init-scale", type=float, default=1.0)
    parser.add_argument("--sinkhorn-iters", type=int, default=20)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path("results/mnist_sinkhorn")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    print("\n=== Loading MNIST ===")
    train_ds = datasets.MNIST(root=args.data_dir, train=True, download=True)
    test_ds = datasets.MNIST(root=args.data_dir, train=False, download=True)

    X_train = train_ds.data.float().unsqueeze(1) / 255.0  # [60000, 1, 28, 28]
    X_test = test_ds.data.float().unsqueeze(1) / 255.0
    y_train = train_ds.targets.numpy()
    y_test = test_ds.targets.numpy()
    print(f"Train: {len(y_train)}, Test: {len(y_test)}")

    train_loader = DataLoader(TensorDataset(X_train), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test), batch_size=args.batch_size)

    # Fixed scramble permutation
    rng = np.random.RandomState(args.seed)
    scramble_perm = rng.permutation(784)

    # Scrambled loaders (scramble applied inside training loop for Sinkhorn,
    # but pre-applied for Conv-Scrambled)
    X_train_scr = X_train.view(-1, 784)[:, scramble_perm].view(-1, 1, 28, 28)
    X_test_scr = X_test.view(-1, 784)[:, scramble_perm].view(-1, 1, 28, 28)
    train_scr_loader = DataLoader(TensorDataset(X_train_scr), batch_size=args.batch_size, shuffle=True)
    test_scr_loader = DataLoader(TensorDataset(X_test_scr), batch_size=args.batch_size)

    # For Sinkhorn: input is scrambled flat vectors, but we feed via the original
    # loader format [B, 1, 28, 28] (reshaped in training loop)
    train_scr_flat_loader = DataLoader(TensorDataset(X_train_scr), batch_size=args.batch_size, shuffle=True)
    test_scr_flat_loader = DataLoader(TensorDataset(X_test_scr), batch_size=args.batch_size)

    # Combined for latent eval
    y_all = np.concatenate([y_train, y_test])

    results = {}

    # ------------------------------------------------------------------
    # Condition 1: Sinkhorn (the main test)
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("=== Sinkhorn VAE (learning to un-scramble) ===")
    print("=" * 60)
    torch.manual_seed(args.seed)
    # Use align_to=1 so grid is exactly 28×28 for 784 features (no padding)
    # Override choose_grid_size by using N=784 directly
    model_sinkhorn = SinkhornVAE(
        N=784,
        d=args.embed_dim,
        latent_dim=args.latent_dim,
        num_sinkhorn_iters=args.sinkhorn_iters,
        decoder_activation="sigmoid",
        affinity_scale=1.0,
        base_channels=args.bc,
    ).to(device)

    t0 = time.time()
    train_sinkhorn_vae_bce(
        model_sinkhorn, train_scr_flat_loader, device, args.epochs,
        lr=args.lr, beta=args.beta, beta_warmup=args.beta_warmup,
        free_bits=args.free_bits, lam=args.lam,
        tau_init=args.tau_init, tau_min=args.tau_min, tau_decay=args.tau_decay,
        use_gumbel=True, embed_init_scale=args.embed_init_scale,
    )
    wall_sinkhorn = time.time() - t0

    recon_s = evaluate_recon_bce_correct(
        model_sinkhorn, test_scr_flat_loader, device, "sinkhorn", tau=args.tau_min
    )
    X_all_scr = torch.cat([X_train_scr, X_test_scr], dim=0)
    all_scr_loader = DataLoader(TensorDataset(X_all_scr), batch_size=args.batch_size)
    latent_s = evaluate_latent(model_sinkhorn, all_scr_loader, y_all, device, "sinkhorn", tau=args.tau_min)
    results["Sinkhorn"] = {**recon_s, **latent_s, "wall_time_sec": wall_sinkhorn}
    print(f"  BCE/px={recon_s['bce_per_pixel']:.4f}  MSE/px={recon_s['mse_per_pixel']:.5f}"
          f"  Sil={latent_s['silhouette']:.3f}  ARI={latent_s['ari']:.3f}"
          f"  Active={latent_s['active_dims']}/32  ({wall_sinkhorn:.1f}s)")

    # ------------------------------------------------------------------
    # Condition 2: Conv-Ordered (upper bound)
    # ------------------------------------------------------------------
    print("\n=== Conv-Ordered (upper bound) ===")
    torch.manual_seed(args.seed)
    model_ordered = ConvVAE(latent_dim=args.latent_dim, bc=args.bc).to(device)
    t0 = time.time()
    train_conv_vae(model_ordered, train_loader, device, args.epochs,
                   args.lr, args.beta, args.beta_warmup, args.free_bits)
    wall_ordered = time.time() - t0
    recon_o = evaluate_recon_bce_correct(model_ordered, test_loader, device, "conv")
    X_all = torch.cat([X_train, X_test], dim=0)
    all_loader = DataLoader(TensorDataset(X_all), batch_size=args.batch_size)
    latent_o = evaluate_latent(model_ordered, all_loader, y_all, device, "conv")
    results["Conv-Ordered"] = {**recon_o, **latent_o, "wall_time_sec": wall_ordered}
    print(f"  BCE/px={recon_o['bce_per_pixel']:.4f}  MSE/px={recon_o['mse_per_pixel']:.5f}"
          f"  Sil={latent_o['silhouette']:.3f}  ARI={latent_o['ari']:.3f}"
          f"  Active={latent_o['active_dims']}/32  ({wall_ordered:.1f}s)")

    # ------------------------------------------------------------------
    # Condition 3: Conv-Scrambled (lower bound)
    # ------------------------------------------------------------------
    print("\n=== Conv-Scrambled (lower bound) ===")
    torch.manual_seed(args.seed)
    model_scrambled = ConvVAE(latent_dim=args.latent_dim, bc=args.bc).to(device)
    t0 = time.time()
    train_conv_vae(model_scrambled, train_scr_loader, device, args.epochs,
                   args.lr, args.beta, args.beta_warmup, args.free_bits)
    wall_scrambled = time.time() - t0
    recon_sc = evaluate_recon_bce_correct(model_scrambled, test_scr_loader, device, "conv")
    all_scr_loader2 = DataLoader(TensorDataset(X_all_scr), batch_size=args.batch_size)
    latent_sc = evaluate_latent(model_scrambled, all_scr_loader2, y_all, device, "conv")
    results["Conv-Scrambled"] = {**recon_sc, **latent_sc, "wall_time_sec": wall_scrambled}
    print(f"  BCE/px={recon_sc['bce_per_pixel']:.4f}  MSE/px={recon_sc['mse_per_pixel']:.5f}"
          f"  Sil={latent_sc['silhouette']:.3f}  ARI={latent_sc['ari']:.3f}"
          f"  Active={latent_sc['active_dims']}/32  ({wall_scrambled:.1f}s)")

    # ------------------------------------------------------------------
    # Condition 4: MLP (arrangement-agnostic)
    # ------------------------------------------------------------------
    print("\n=== MLP-VAE (arrangement-agnostic) ===")
    torch.manual_seed(args.seed)
    model_mlp = MLPVAE(N=784, latent_dim=args.latent_dim).to(device)
    t0 = time.time()
    train_mlp_vae(model_mlp, train_loader, device, args.epochs,
                  args.lr, args.beta, args.beta_warmup, args.free_bits)
    wall_mlp = time.time() - t0
    recon_m = evaluate_recon_bce_correct(model_mlp, test_loader, device, "mlp")
    latent_m = evaluate_latent(model_mlp, all_loader, y_all, device, "mlp")
    results["MLP"] = {**recon_m, **latent_m, "wall_time_sec": wall_mlp}
    print(f"  BCE/px={recon_m['bce_per_pixel']:.4f}  MSE/px={recon_m['mse_per_pixel']:.5f}"
          f"  Sil={latent_m['silhouette']:.3f}  ARI={latent_m['ari']:.3f}"
          f"  Active={latent_m['active_dims']}/32  ({wall_mlp:.1f}s)")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("MNIST Sinkhorn Oracle — Summary")
    print("=" * 75)
    print(f"{'Condition':<18} {'BCE/px':>8} {'MSE/px':>10} {'Active':>7} {'Sil':>7} {'ARI':>7}")
    print("-" * 75)
    for name, r in results.items():
        print(f"{name:<18} {r['bce_per_pixel']:8.4f} {r['mse_per_pixel']:10.5f}"
              f" {r['active_dims']:5d}/32 {r['silhouette']:7.3f} {r['ari']:7.3f}")

    # Save results
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results → {out_dir / 'results.json'}")

    # ------------------------------------------------------------------
    # Visualizations
    # ------------------------------------------------------------------
    print("\n=== Generating visualizations ===")

    # Pick one per digit 0-9
    sample_idx = []
    for digit in range(10):
        idx = np.where(y_test == digit)[0][0]
        sample_idx.append(idx)
    sample_idx = np.array(sample_idx)
    sample_imgs = X_test[sample_idx]  # [10, 1, 28, 28]

    # 1. Sinkhorn rearrangement visualization
    plot_sinkhorn_rearranged(
        model_sinkhorn, sample_imgs, scramble_perm, device,
        str(out_dir / "sinkhorn_rearranged.png"),
        tau=args.tau_min, n_samples=10,
    )

    # 2. Arrangement heatmap
    plot_arrangement_heatmap(
        model_sinkhorn, scramble_perm,
        str(out_dir / "arrangement_heatmap.png"),
    )

    # 3. Reconstruction comparison across all conditions (in original pixel space)
    recon_dict = {}
    model_ordered.eval()
    model_scrambled.eval()
    model_mlp.eval()
    model_sinkhorn.eval()

    with torch.no_grad():
        # Conv-Ordered
        x_hat_o, _, _ = model_ordered(sample_imgs.to(device))
        recon_dict["Conv-Ordered"] = x_hat_o.cpu().squeeze(1).numpy()

        # Conv-Scrambled → un-scramble back
        inv_scramble = np.argsort(scramble_perm)
        sample_scr = sample_imgs.view(-1, 784)[:, scramble_perm].view(-1, 1, 28, 28)
        x_hat_sc, _, _ = model_scrambled(sample_scr.to(device))
        x_hat_sc_flat = x_hat_sc.cpu().view(-1, 784).numpy()[:, inv_scramble]
        recon_dict["Conv-Scrambled\n(un-scrambled)"] = x_hat_sc_flat

        # MLP
        x_hat_m, _, _ = model_mlp(sample_imgs.view(-1, 784).to(device))
        recon_dict["MLP"] = x_hat_m.cpu().numpy()

        # Sinkhorn → un-permute back to original space
        sample_scr_flat = sample_imgs.view(-1, 784)[:, scramble_perm].to(device)
        I, I_hat, _, _, P = model_sinkhorn(sample_scr_flat, tau=args.tau_min, use_gumbel=False)
        feature_order = model_sinkhorn.get_feature_order()
        P_hard_np = np.zeros((784, 784))
        P_hard_np[np.arange(784), feature_order] = 1.0
        P_hard = torch.tensor(P_hard_np, dtype=torch.float32, device=device)
        I_hat_flat = I_hat[:, 0].reshape(-1, model_sinkhorn.H * model_sinkhorn.W)[:, :784]
        x_hat_scr = (I_hat_flat @ P_hard.T).cpu().numpy()  # back to scrambled
        x_hat_orig = x_hat_scr[:, inv_scramble]  # back to original
        recon_dict["Sinkhorn\n(un-permuted)"] = x_hat_orig

    plot_comparison_grid(
        sample_imgs, recon_dict,
        str(out_dir / "reconstruction_comparison.png"), n_samples=10,
    )

    # 4. Metrics bar chart
    plot_metrics(results, str(out_dir / "metrics_comparison.png"))

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
