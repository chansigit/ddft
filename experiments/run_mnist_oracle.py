#!/usr/bin/env python
"""MNIST Oracle Experiment: Can our Conv-VAE exploit known spatial structure?

Tests whether the Conv-VAE architecture benefits from correct spatial arrangement
by comparing reconstruction on ordered vs scrambled MNIST pixels.

Conditions:
| Condition       | Model   | Input arrangement                         |
|-----------------|---------|-------------------------------------------|
| Conv-Ordered    | ConvVAE | Natural 28×28 pixel order (structure ✓)   |
| Conv-Scrambled  | ConvVAE | Fixed random perm of 784 px → 28×28       |
| MLP             | MLPVAE  | Flat 784-vector (no spatial assumption)    |

Loss: BCE (sum per sample, mean over batch) + beta * KL (with free bits).

Tensor shape ledger (ConvVAE, K=32, bc=32):
    # Encoder
    x       : [B, 1, 28, 28]
    h1      : [B, 32, 14, 14]   # Conv2d(1,32,3,stride=2,pad=1) + BN + ReLU
    h2      : [B, 64, 7, 7]     # Conv2d(32,64,3,stride=2,pad=1) + BN + ReLU
    flat    : [B, 3136]          # flatten
    mu      : [B, 32]            # Linear(3136, 32)
    log_var : [B, 32]            # Linear(3136, 32)
    # Decoder
    z       : [B, 32]
    d_fc    : [B, 3136]          # Linear(32, 3136) → reshape [B, 64, 7, 7]
    d1      : [B, 32, 14, 14]   # ConvTranspose2d(64,32,3,stride=2,pad=1,opad=1) + BN + ReLU
    x_hat   : [B, 1, 28, 28]    # ConvTranspose2d(32,1,3,stride=2,pad=1,opad=1) + Sigmoid

Visualization outputs:
    - mnist_oracle_grid.png: Original / Scrambled-Input / Reconstructions for 8 test digits
    - mnist_oracle_metrics.png: Bar chart comparing BCE and MSE across conditions

Usage:
    python experiments/run_mnist_oracle.py --epochs 50
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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


# ===================================================================
# Models
# ===================================================================


class ConvVAE(nn.Module):
    """Conv-VAE for 28×28 single-channel images.

    Tensor shape ledger (bc=32, K=32):
        x       : [B, 1, 28, 28]
        h1      : [B, bc, 14, 14]   # Conv(1→bc, 3×3, s2, p1) + BN + ReLU
        h2      : [B, 2bc, 7, 7]    # Conv(bc→2bc, 3×3, s2, p1) + BN + ReLU
        flat    : [B, 2bc*49]
        mu/lv   : [B, K]
        ---
        d_fc    : [B, 2bc*49] → reshape [B, 2bc, 7, 7]
        d1      : [B, bc, 14, 14]   # ConvT(2bc→bc, 3×3, s2, p1, op1) + BN + ReLU
        x_hat   : [B, 1, 28, 28]    # ConvT(bc→1, 3×3, s2, p1, op1) + Sigmoid
    """

    def __init__(self, latent_dim: int = 32, bc: int = 32) -> None:
        super().__init__()
        self.bc = bc
        flat_dim = bc * 2 * 7 * 7  # 3136 for bc=32

        # Encoder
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

        # Decoder
        self.fc_dec = nn.Linear(latent_dim, flat_dim)
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(
                bc * 2, bc, 3, stride=2, padding=1, output_padding=1
            ),
            nn.BatchNorm2d(bc),
            nn.ReLU(),
            nn.ConvTranspose2d(bc, 1, 3, stride=2, padding=1, output_padding=1),
            nn.Sigmoid(),
        )

        n_params = sum(p.numel() for p in self.parameters())
        print(f"ConvVAE: bc={bc}, latent={latent_dim}, params={n_params:,}")

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.enc(x).flatten(1)  # [B, 2bc*7*7]
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z).view(-1, self.bc * 2, 7, 7)
        return self.dec(h)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decode(z), mu, logvar


class MLPVAE(nn.Module):
    """MLP-VAE for flat 784-vector input (no spatial assumption).

    Tensor shape ledger (N=784, K=32):
        x       : [B, 784]
        h1      : [B, 256]   # Linear(784, 256) + ReLU
        h2      : [B, 128]   # Linear(256, 128) + ReLU
        mu/lv   : [B, K]
        ---
        d1      : [B, 128]   # Linear(K, 128) + BN + ReLU
        d2      : [B, 256]   # Linear(128, 256) + BN + ReLU
        x_hat   : [B, 784]   # Linear(256, 784) + Sigmoid
    """

    def __init__(self, N: int = 784, latent_dim: int = 32) -> None:
        super().__init__()
        self.N = N
        # Encoder (no BN)
        self.encoder = nn.Sequential(
            nn.Linear(N, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU()
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)
        # Decoder (BN OK)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, N),
            nn.Sigmoid(),
        )
        n_params = sum(p.numel() for p in self.parameters())
        print(f"MLPVAE: N={N}, latent={latent_dim}, params={n_params:,}")

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        x_hat = self.decoder(z)
        return x_hat, mu, logvar


# ===================================================================
# Training
# ===================================================================


def train_vae(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float = 1e-3,
    beta: float = 1.0,
    beta_warmup: int = 10,
    free_bits: float = 0.25,
    is_conv: bool = True,
) -> None:
    """Train VAE with BCE + KL (free bits + beta warmup)."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()

    for epoch in range(epochs):
        b = min(beta * (epoch + 1) / beta_warmup, beta) if beta_warmup > 0 else beta
        epoch_loss = 0.0
        n_batches = 0

        for (x,) in train_loader:
            x = x.to(device)

            if is_conv:
                x_hat, mu, logvar = model(x)  # x: [B,1,28,28]
                # BCE: sum per sample, mean over batch
                recon = F.binary_cross_entropy(
                    x_hat, x, reduction="none"
                ).sum(dim=(1, 2, 3)).mean()
            else:
                x_flat = x.view(x.size(0), -1)  # [B, 784]
                x_hat, mu, logvar = model(x_flat)
                recon = F.binary_cross_entropy(
                    x_hat, x_flat, reduction="none"
                ).sum(dim=1).mean()

            # KL with free bits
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

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  epoch {epoch+1:3d}/{epochs}  loss={epoch_loss/n_batches:.4f}")


# ===================================================================
# Evaluation
# ===================================================================


def evaluate_reconstruction(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    is_conv: bool = True,
) -> Dict[str, float]:
    """Compute BCE/pixel and MSE/pixel on test set."""
    model.eval()
    total_bce = 0.0
    total_mse = 0.0
    n = 0

    with torch.no_grad():
        for (x,) in test_loader:
            x = x.to(device)
            if is_conv:
                x_hat, mu, logvar = model(x)
                bce = F.binary_cross_entropy(x_hat, x, reduction="none")
                mse = (x_hat - x).pow(2)
                total_bce += bce.sum().item()
                total_mse += mse.sum().item()
            else:
                x_flat = x.view(x.size(0), -1)
                x_hat, mu, logvar = model(x_flat)
                bce = F.binary_cross_entropy(x_hat, x_flat, reduction="none")
                mse = (x_hat - x_flat).pow(2)
                total_bce += bce.sum().item()
                total_mse += mse.sum().item()
            n += x.size(0)

    return {
        "bce_per_pixel": total_bce / (n * 784),
        "mse_per_pixel": total_mse / (n * 784),
        "bce_per_sample": total_bce / n,
        "mse_per_sample": total_mse / n,
    }


def evaluate_latent(
    model: nn.Module,
    data_loader: DataLoader,
    labels: np.ndarray,
    device: torch.device,
    is_conv: bool = True,
) -> Dict[str, float]:
    """Compute latent quality metrics: active dims, silhouette, ARI."""
    model.eval()
    mus = []
    with torch.no_grad():
        for (x,) in data_loader:
            x = x.to(device)
            if is_conv:
                mu, _ = model.encode(x)
            else:
                mu, _ = model.encode(x.view(x.size(0), -1))
            mus.append(mu.cpu())

    mu_all = torch.cat(mus, dim=0).numpy()  # [N_total, K]

    # Active dims: var(mu) > 0.01
    active = int((mu_all.var(axis=0) > 0.01).sum())

    # Silhouette score
    try:
        sil = float(silhouette_score(mu_all, labels, sample_size=min(5000, len(labels))))
    except Exception:
        sil = float("nan")

    # ARI (KMeans)
    n_clusters = len(np.unique(labels))
    km = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
    pred = km.fit_predict(mu_all)
    ari = float(adjusted_rand_score(labels, pred))

    return {"active_dims": active, "silhouette": sil, "ari": ari}


# ===================================================================
# Visualization
# ===================================================================


def get_sample_reconstructions(
    model: nn.Module,
    test_images: torch.Tensor,
    device: torch.device,
    perm: np.ndarray | None,
    is_conv: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Get input images and reconstructions for visualization.

    Returns:
        input_imgs:  [N, 28, 28] — what the model actually sees (after perm)
        recon_imgs:  [N, 28, 28] — model output (in model's pixel order)
    """
    model.eval()
    with torch.no_grad():
        x = test_images.to(device)
        if is_conv:
            x_hat, _, _ = model(x)
            return x.cpu().squeeze(1).numpy(), x_hat.cpu().squeeze(1).numpy()
        else:
            x_flat = x.view(x.size(0), -1)
            x_hat, _, _ = model(x_flat)
            return (
                x_flat.cpu().view(-1, 28, 28).numpy(),
                x_hat.cpu().view(-1, 28, 28).numpy(),
            )


def plot_reconstruction_grid(
    original_imgs: np.ndarray,
    conditions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    perm: np.ndarray,
    save_path: str,
    n_samples: int = 8,
) -> None:
    """Plot reconstruction comparison grid.

    Rows per condition: (1) model input, (2) reconstruction
    Plus top row: original MNIST images.

    For scrambled condition, also show the inverse-permuted reconstruction
    (reconstruction mapped back to original pixel order).
    """
    inv_perm = np.argsort(perm)

    n_conditions = len(conditions)
    # Rows: original + per condition (input + recon + optionally unscrambled)
    # Row 0: original images
    # For ordered:   row 1 = recon
    # For scrambled:  row 2 = scrambled input, row 3 = recon (scrambled space),
    #                 row 4 = recon mapped back to original space
    # For MLP:       row 5 = recon
    n_rows = 1 + 1 + 3 + 1  # original + ordered_recon + scrambled(input,recon,unscrambled) + mlp_recon
    fig, axes = plt.subplots(n_rows, n_samples, figsize=(n_samples * 1.8, n_rows * 1.8))

    row_labels = [
        "Original",
        "Conv-Ordered\nReconstruction",
        "Conv-Scrambled\nInput",
        "Conv-Scrambled\nReconstruction",
        "Conv-Scrambled\nRecon→Unscramble",
        "MLP\nReconstruction",
    ]

    for row in range(n_rows):
        for col in range(n_samples):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=8, rotation=0, ha="right", va="center")

    # Row 0: original images
    for i in range(n_samples):
        axes[0, i].imshow(original_imgs[i], cmap="gray", vmin=0, vmax=1)

    # Row 1: Conv-Ordered reconstruction
    if "Conv-Ordered" in conditions:
        inp, recon = conditions["Conv-Ordered"]
        for i in range(n_samples):
            axes[1, i].imshow(recon[i], cmap="gray", vmin=0, vmax=1)

    # Rows 2-4: Conv-Scrambled
    if "Conv-Scrambled" in conditions:
        inp, recon = conditions["Conv-Scrambled"]
        for i in range(n_samples):
            # Row 2: scrambled input (what the conv sees)
            axes[2, i].imshow(inp[i], cmap="gray", vmin=0, vmax=1)
            # Row 3: reconstruction in scrambled space
            axes[3, i].imshow(recon[i], cmap="gray", vmin=0, vmax=1)
            # Row 4: reconstruction un-scrambled back to original pixel order
            recon_flat = recon[i].reshape(784)
            unscrambled = recon_flat[inv_perm].reshape(28, 28)
            axes[4, i].imshow(unscrambled, cmap="gray", vmin=0, vmax=1)

    # Row 5: MLP reconstruction
    if "MLP" in conditions:
        inp, recon = conditions["MLP"]
        for i in range(n_samples):
            axes[5, i].imshow(recon[i], cmap="gray", vmin=0, vmax=1)

    plt.suptitle("MNIST Oracle: Conv-VAE Ordered vs Scrambled vs MLP", fontsize=12, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved reconstruction grid → {save_path}")


def plot_metrics_bar(results: Dict[str, Dict], save_path: str) -> None:
    """Bar chart comparing BCE/pixel and MSE/pixel across conditions."""
    conditions = list(results.keys())
    bce_vals = [results[c]["bce_per_pixel"] for c in conditions]
    mse_vals = [results[c]["mse_per_pixel"] for c in conditions]
    sil_vals = [results[c].get("silhouette", 0) for c in conditions]
    ari_vals = [results[c].get("ari", 0) for c in conditions]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    colors = ["#2ecc71", "#e74c3c", "#3498db"]  # green, red, blue

    # BCE
    bars = axes[0].bar(conditions, bce_vals, color=colors)
    axes[0].set_title("BCE / pixel")
    axes[0].set_ylabel("nats")
    for bar, v in zip(bars, bce_vals):
        axes[0].text(bar.get_x() + bar.get_width() / 2, v, f"{v:.4f}",
                     ha="center", va="bottom", fontsize=9)

    # MSE
    bars = axes[1].bar(conditions, mse_vals, color=colors)
    axes[1].set_title("MSE / pixel")
    for bar, v in zip(bars, mse_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, v, f"{v:.5f}",
                     ha="center", va="bottom", fontsize=9)

    # Silhouette
    bars = axes[2].bar(conditions, sil_vals, color=colors)
    axes[2].set_title("Silhouette Score")
    axes[2].axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    for bar, v in zip(bars, sil_vals):
        axes[2].text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}",
                     ha="center", va="bottom" if v >= 0 else "top", fontsize=9)

    # ARI
    bars = axes[3].bar(conditions, ari_vals, color=colors)
    axes[3].set_title("Adjusted Rand Index")
    for bar, v in zip(bars, ari_vals):
        axes[3].text(bar.get_x() + bar.get_width() / 2, v, f"{v:.3f}",
                     ha="center", va="bottom", fontsize=9)

    plt.suptitle("MNIST Oracle: Metrics Comparison", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved metrics bar chart → {save_path}")


# ===================================================================
# Data preparation
# ===================================================================


def load_mnist(
    data_dir: str, batch_size: int = 256
) -> Tuple[DataLoader, DataLoader, np.ndarray, np.ndarray]:
    """Load MNIST, return train/test loaders and labels.

    Returns images as [N, 1, 28, 28] float32 in [0, 1].
    """
    train_ds = datasets.MNIST(root=data_dir, train=True, download=True)
    test_ds = datasets.MNIST(root=data_dir, train=False, download=True)

    X_train = train_ds.data.float().unsqueeze(1) / 255.0  # [60000, 1, 28, 28]
    X_test = test_ds.data.float().unsqueeze(1) / 255.0  # [10000, 1, 28, 28]
    y_train = train_ds.targets.numpy()
    y_test = test_ds.targets.numpy()

    train_loader = DataLoader(
        TensorDataset(X_train), batch_size=batch_size, shuffle=True
    )
    test_loader = DataLoader(TensorDataset(X_test), batch_size=batch_size)

    return train_loader, test_loader, y_train, y_test


def scramble_loader(
    loader: DataLoader, perm: np.ndarray, batch_size: int = 256, shuffle: bool = True
) -> DataLoader:
    """Apply fixed pixel permutation to all images in loader."""
    all_x = []
    for (x,) in loader:
        x_flat = x.view(x.size(0), 784)[:, perm]  # [B, 784]
        all_x.append(x_flat.view(x.size(0), 1, 28, 28))
    X = torch.cat(all_x, dim=0)
    return DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=shuffle)


# ===================================================================
# Main
# ===================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST Oracle Experiment")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--beta-warmup", type=int, default=10)
    parser.add_argument("--free-bits", type=float, default=0.25)
    parser.add_argument("--latent-dim", type=int, default=32)
    parser.add_argument("--bc", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=str, default="./data")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path("results/mnist_oracle")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    print("\n=== Loading MNIST ===")
    train_loader, test_loader, y_train, y_test = load_mnist(
        args.data_dir, args.batch_size
    )
    print(f"Train: {len(y_train)}, Test: {len(y_test)}, Classes: {len(np.unique(y_test))}")

    # Fixed random permutation for scrambling
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(784)

    train_scrambled = scramble_loader(train_loader, perm, args.batch_size, shuffle=True)
    test_scrambled = scramble_loader(test_loader, perm, args.batch_size, shuffle=False)

    # Combined data for latent evaluation
    X_all = torch.cat([
        torch.cat([x for (x,) in train_loader], dim=0),
        torch.cat([x for (x,) in test_loader], dim=0),
    ], dim=0)  # [70000, 1, 28, 28]
    y_all = np.concatenate([y_train, y_test])
    all_loader = DataLoader(TensorDataset(X_all), batch_size=args.batch_size)

    X_all_scrambled = X_all.view(-1, 784)[:, perm].view(-1, 1, 28, 28)
    all_scrambled_loader = DataLoader(
        TensorDataset(X_all_scrambled), batch_size=args.batch_size
    )

    results = {}

    # --- Condition 1: Conv-Ordered ---
    print("\n=== Conv-Ordered (natural pixel arrangement) ===")
    torch.manual_seed(args.seed)
    model_ordered = ConvVAE(latent_dim=args.latent_dim, bc=args.bc).to(device)
    t0 = time.time()
    train_vae(
        model_ordered, train_loader, device, args.epochs,
        args.lr, args.beta, args.beta_warmup, args.free_bits, is_conv=True,
    )
    wall_ordered = time.time() - t0
    recon_ordered = evaluate_reconstruction(model_ordered, test_loader, device, is_conv=True)
    latent_ordered = evaluate_latent(model_ordered, all_loader, y_all, device, is_conv=True)
    results["Conv-Ordered"] = {**recon_ordered, **latent_ordered, "wall_time_sec": wall_ordered}
    print(f"  BCE/px={recon_ordered['bce_per_pixel']:.4f}  MSE/px={recon_ordered['mse_per_pixel']:.5f}"
          f"  Sil={latent_ordered['silhouette']:.3f}  ARI={latent_ordered['ari']:.3f}"
          f"  Active={latent_ordered['active_dims']}/32  ({wall_ordered:.1f}s)")

    # --- Condition 2: Conv-Scrambled ---
    print("\n=== Conv-Scrambled (random pixel permutation) ===")
    torch.manual_seed(args.seed)
    model_scrambled = ConvVAE(latent_dim=args.latent_dim, bc=args.bc).to(device)
    t0 = time.time()
    train_vae(
        model_scrambled, train_scrambled, device, args.epochs,
        args.lr, args.beta, args.beta_warmup, args.free_bits, is_conv=True,
    )
    wall_scrambled = time.time() - t0
    recon_scrambled = evaluate_reconstruction(
        model_scrambled, test_scrambled, device, is_conv=True
    )
    latent_scrambled = evaluate_latent(
        model_scrambled, all_scrambled_loader, y_all, device, is_conv=True
    )
    results["Conv-Scrambled"] = {
        **recon_scrambled, **latent_scrambled, "wall_time_sec": wall_scrambled
    }
    print(f"  BCE/px={recon_scrambled['bce_per_pixel']:.4f}  MSE/px={recon_scrambled['mse_per_pixel']:.5f}"
          f"  Sil={latent_scrambled['silhouette']:.3f}  ARI={latent_scrambled['ari']:.3f}"
          f"  Active={latent_scrambled['active_dims']}/32  ({wall_scrambled:.1f}s)")

    # --- Condition 3: MLP ---
    print("\n=== MLP-VAE (no spatial assumption) ===")
    torch.manual_seed(args.seed)
    model_mlp = MLPVAE(N=784, latent_dim=args.latent_dim).to(device)
    t0 = time.time()
    train_vae(
        model_mlp, train_loader, device, args.epochs,
        args.lr, args.beta, args.beta_warmup, args.free_bits, is_conv=False,
    )
    wall_mlp = time.time() - t0
    recon_mlp = evaluate_reconstruction(model_mlp, test_loader, device, is_conv=False)
    latent_mlp = evaluate_latent(model_mlp, all_loader, y_all, device, is_conv=False)
    results["MLP"] = {**recon_mlp, **latent_mlp, "wall_time_sec": wall_mlp}
    print(f"  BCE/px={recon_mlp['bce_per_pixel']:.4f}  MSE/px={recon_mlp['mse_per_pixel']:.5f}"
          f"  Sil={latent_mlp['silhouette']:.3f}  ARI={latent_mlp['ari']:.3f}"
          f"  Active={latent_mlp['active_dims']}/32  ({wall_mlp:.1f}s)")

    # --- Summary ---
    print("\n" + "=" * 70)
    print("MNIST Oracle Experiment — Summary")
    print("=" * 70)
    print(f"{'Condition':<18} {'BCE/px':>8} {'MSE/px':>10} {'Active':>7} {'Sil':>7} {'ARI':>7}")
    print("-" * 70)
    for name, r in results.items():
        print(f"{name:<18} {r['bce_per_pixel']:8.4f} {r['mse_per_pixel']:10.5f}"
              f" {r['active_dims']:5d}/32 {r['silhouette']:7.3f} {r['ari']:7.3f}")

    delta_bce = (
        (results["Conv-Scrambled"]["bce_per_pixel"] - results["Conv-Ordered"]["bce_per_pixel"])
        / results["Conv-Ordered"]["bce_per_pixel"]
        * 100
    )
    delta_mse = (
        (results["Conv-Scrambled"]["mse_per_pixel"] - results["Conv-Ordered"]["mse_per_pixel"])
        / results["Conv-Ordered"]["mse_per_pixel"]
        * 100
    )
    print(f"\nScrambled vs Ordered: BCE +{delta_bce:.1f}%, MSE +{delta_mse:.1f}%")

    # --- Save results ---
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved results → {out_dir / 'results.json'}")

    # --- Visualizations ---
    print("\n=== Generating visualizations ===")

    # Pick one sample per digit (0-7) from test set for visualization
    sample_indices = []
    for digit in range(8):
        idx = np.where(y_test == digit)[0][0]
        sample_indices.append(idx)
    sample_indices = np.array(sample_indices)

    # Get original test images
    X_test_tensor = torch.cat([x for (x,) in test_loader], dim=0)
    original_imgs = X_test_tensor[sample_indices].squeeze(1).numpy()  # [8, 28, 28]

    # Get reconstructions for each condition
    vis_conditions = {}

    # Conv-Ordered
    sample_ordered = X_test_tensor[sample_indices]
    inp_o, rec_o = get_sample_reconstructions(model_ordered, sample_ordered, device, None, is_conv=True)
    vis_conditions["Conv-Ordered"] = (inp_o, rec_o)

    # Conv-Scrambled
    X_test_scrambled = X_test_tensor.view(-1, 784)[:, perm].view(-1, 1, 28, 28)
    sample_scrambled = X_test_scrambled[sample_indices]
    inp_s, rec_s = get_sample_reconstructions(model_scrambled, sample_scrambled, device, perm, is_conv=True)
    vis_conditions["Conv-Scrambled"] = (inp_s, rec_s)

    # MLP
    sample_mlp = X_test_tensor[sample_indices]
    inp_m, rec_m = get_sample_reconstructions(model_mlp, sample_mlp, device, None, is_conv=False)
    vis_conditions["MLP"] = (inp_m, rec_m)

    # Reconstruction grid
    plot_reconstruction_grid(
        original_imgs, vis_conditions, perm,
        str(out_dir / "mnist_oracle_grid.png"), n_samples=8,
    )

    # Metrics bar chart
    plot_metrics_bar(results, str(out_dir / "mnist_oracle_metrics.png"))

    # --- Conclusion ---
    print("\n" + "=" * 70)
    if delta_bce > 5:
        print("CONCLUSION: Conv-VAE DOES exploit spatial structure on MNIST.")
        print(f"  Scrambling hurts BCE by {delta_bce:.1f}%.")
        print("  → scRNA-seq likely lacks exploitable spatial structure (supports H1).")
    else:
        print("CONCLUSION: Conv-VAE does NOT exploit spatial structure even on MNIST.")
        print(f"  Scrambling only changes BCE by {delta_bce:.1f}%.")
        print("  → Our Conv-VAE architecture is inherently arrangement-insensitive.")
    print("=" * 70)


if __name__ == "__main__":
    main()
