"""Corrected VAE Comparison: MLP-VAE baseline + Conv conditions.

Critical fix: All VAE training loops now use sum-over-features, mean-over-batch
for reconstruction loss, matching the KL convention. Previous versions used
mean-over-features which made KL ~62x too strong (N=2000, K=32), causing
universal posterior collapse.

Five conditions:
| Condition | Model                   | What it tests                          |
|-----------|-------------------------|----------------------------------------|
| MLP-VAE   | MLPVAE (no BN encoder)  | Strong baseline — no Conv, no arrange  |
| Conv-B0   | FixedArrangementVAE     | Hard random perm → Conv encode/decode  |
| Conv-C0   | MixingVAE(identity)     | Conv, no mixing — features natural ord |
| Conv-C2   | SinkhornVAE (τ anneal)  | Conv + learnable DS soft mixing        |
| Conv-C5   | SinkhornVAE (τ=1 fixed) | Conv + DS soft mixing, no annealing    |

Tensor shape ledger (MLPVAE, N=2000, K=32):
    # Encoder (NO BatchNorm — avoids leaking batch stats into mu/logvar)
    x       : [B, 2000]
    h1      : [B, 256]    # Linear(2000, 256) + ReLU
    h2      : [B, 128]    # Linear(256, 128) + ReLU
    mu      : [B, 32]     # Linear(128, 32)
    log_var : [B, 32]     # Linear(128, 32)
    # Decoder (BN OK — helps reconstruction, doesn't affect posterior)
    z       : [B, 32]
    d1      : [B, 128]    # Linear(32, 128) + BN + ReLU
    d2      : [B, 256]    # Linear(128, 256) + BN + ReLU
    x_hat   : [B, 2000]   # Linear(256, 2000) + Sigmoid

Usage:
    python experiments/run_vae_comparison.py --epochs 200
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from experiments.run_experiment import (
    FixedArrangementVAE,
    random_arrangement,
)
from experiments.run_mixing_ablation import MixingVAE
from src.data.loaders import load_pbmc3k
from src.models.sinkhorn_vae import (
    EPSILON,
    SinkhornVAE,
    choose_grid_size,
)


# ===================================================================
# MLPVAE — Strong baseline (no BN in encoder, wider bottleneck)
# ===================================================================


class MLPVAE(nn.Module):
    """Plain MLP-based VAE with no BatchNorm in encoder.

    Key design choices vs old MLPVAE:
    - NO BatchNorm in encoder: BN normalizes activations feeding into mu/logvar,
      leaking batch statistics and interfering with posterior learning.
    - Wider bottleneck: 2000→256→128→K instead of 2000→256→64→K
      (less aggressive compression before the latent layer).
    - BN in decoder is fine (helps reconstruction, doesn't affect posterior).

    Tensor shape ledger (N=2000, K=32):
        # Encoder (NO BN)
        x       : [B, 2000]
        h1      : [B, 256]    # Linear(2000, 256) + ReLU
        h2      : [B, 128]    # Linear(256, 128) + ReLU
        mu      : [B, 32]     # Linear(128, 32)
        log_var : [B, 32]     # Linear(128, 32)
        # Decoder (BN OK)
        z       : [B, 32]
        d1      : [B, 128]    # Linear(32, 128) + BN + ReLU
        d2      : [B, 256]    # Linear(128, 256) + BN + ReLU
        x_hat   : [B, 2000]   # Linear(256, 2000) + Sigmoid

    Parameter count: ~1.1M (comparable to Conv-VAE ~1.0M with base_channels=32).
    """

    def __init__(self, N: int, latent_dim: int = 32) -> None:
        super().__init__()
        self.N = N
        self.latent_dim = latent_dim

        # Encoder: [B, N] -> [B, 128] — NO BatchNorm
        self.encoder = nn.Sequential(
            nn.Linear(N, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, latent_dim)
        self.fc_logvar = nn.Linear(128, latent_dim)

        # Decoder: [B, K] -> [B, N] — BN is OK here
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
        h = self.encoder(x)  # [B, 128]
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        return mu + std * torch.randn_like(std)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)  # [B, N]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        x_hat = self.decode(z)
        return x_hat, mu, log_var


# ===================================================================
# Training functions with corrected loss + free bits + KL warmup
# ===================================================================


def train_mlp_vae(
    model: MLPVAE,
    dataloader: DataLoader,
    device: torch.device,
    num_epochs: int = 200,
    lr: float = 1e-3,
    beta: float = 1.0,
    beta_warmup: int = 50,
    free_bits: float = 0.0,
) -> List[Dict[str, float]]:
    """Train MLPVAE with corrected loss, KL warmup, and free bits.

    Loss = sum_N(MSE) + beta_t * sum_K(KL_with_free_bits), mean over batch.

    Free bits: clamp per-dim KL to at least free_bits nats, preventing
    individual dimension collapse while still allowing global KL optimization.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: List[Dict[str, float]] = []

    for epoch in range(num_epochs):
        model.train()
        epoch_losses: Dict[str, float] = {}

        # KL warmup
        if beta_warmup > 0 and epoch < beta_warmup:
            current_beta = beta * (epoch + 1) / beta_warmup
        else:
            current_beta = beta

        for batch in dataloader:
            x = batch[0].to(device)  # [B, N]
            x_hat, mu, log_var = model(x)

            # Reconstruction: sum over N features per sample, mean over batch
            recon_loss = ((x_hat - x) ** 2).sum(dim=1).mean()

            # KL with free bits: sum over K dims per sample, mean over batch
            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())  # [B, K]
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl_loss = kl_per_dim.sum(dim=1).mean()

            total_loss = recon_loss + current_beta * kl_loss

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            for k, v in {"total": total_loss, "recon": recon_loss, "kl": kl_loss}.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v.item()

        n_batches = len(dataloader)
        avg = {k: v / n_batches for k, v in epoch_losses.items()}
        history.append(avg)

        if (epoch + 1) % 10 == 0:
            print(
                f"  [MLP] Epoch {epoch + 1}/{num_epochs} | "
                f"beta={current_beta:.4f} | "
                f"recon={avg['recon']:.4f} | kl={avg['kl']:.4f}"
            )

    return history


def train_conv_vae(
    model: FixedArrangementVAE,
    dataloader: DataLoader,
    device: torch.device,
    num_epochs: int = 200,
    lr: float = 1e-3,
    beta: float = 1.0,
    beta_warmup: int = 50,
    free_bits: float = 0.0,
) -> List[Dict[str, float]]:
    """Train FixedArrangementVAE with corrected loss, KL warmup, and free bits."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: List[Dict[str, float]] = []
    mask = model.recon_mask  # [1, 1, H, W]

    for epoch in range(num_epochs):
        model.train()
        epoch_losses: Dict[str, float] = {}

        if beta_warmup > 0 and epoch < beta_warmup:
            current_beta = beta * (epoch + 1) / beta_warmup
        else:
            current_beta = beta

        for batch in dataloader:
            x = batch[0].to(device)
            I, I_hat, mu, log_var = model(x)

            # Masked recon: sum over valid pixels per sample, mean over batch
            diff_sq = (I_hat - I) ** 2
            recon_loss = (diff_sq * mask).sum(dim=(1, 2, 3)).mean()

            # KL with free bits
            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())  # [B, K]
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl_loss = kl_per_dim.sum(dim=1).mean()

            total_loss = recon_loss + current_beta * kl_loss

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            for k, v in {"total": total_loss, "recon": recon_loss, "kl": kl_loss}.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v.item()

        n_batches = len(dataloader)
        avg = {k: v / n_batches for k, v in epoch_losses.items()}
        history.append(avg)

        if (epoch + 1) % 10 == 0:
            print(
                f"  [Conv] Epoch {epoch + 1}/{num_epochs} | "
                f"beta={current_beta:.4f} | "
                f"recon={avg['recon']:.4f} | kl={avg['kl']:.4f}"
            )

    return history


def train_mixing_vae_corrected(
    model: MixingVAE,
    dataloader: DataLoader,
    device: torch.device,
    num_epochs: int = 200,
    lr: float = 1e-3,
    beta: float = 1.0,
    beta_warmup: int = 50,
    free_bits: float = 0.0,
) -> List[Dict[str, float]]:
    """Train MixingVAE (C0 identity) with corrected loss, KL warmup, and free bits."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: List[Dict[str, float]] = []
    mask = model.recon_mask

    for epoch in range(num_epochs):
        model.train()
        epoch_losses: Dict[str, float] = {}

        if beta_warmup > 0 and epoch < beta_warmup:
            current_beta = beta * (epoch + 1) / beta_warmup
        else:
            current_beta = beta

        for batch in dataloader:
            x = batch[0].to(device)
            I, I_hat, mu, log_var = model(x)

            diff_sq = (I_hat - I) ** 2
            recon_loss = (diff_sq * mask).sum(dim=(1, 2, 3)).mean()

            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl_loss = kl_per_dim.sum(dim=1).mean()

            total_loss = recon_loss + current_beta * kl_loss

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            for k, v in {"total": total_loss, "recon": recon_loss, "kl": kl_loss}.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v.item()

        n_batches = len(dataloader)
        avg = {k: v / n_batches for k, v in epoch_losses.items()}
        history.append(avg)

        if (epoch + 1) % 10 == 0:
            print(
                f"  [{model.mixing_mode}] Epoch {epoch + 1}/{num_epochs} | "
                f"beta={current_beta:.4f} | "
                f"recon={avg['recon']:.4f} | kl={avg['kl']:.4f}"
            )

    return history


def train_sinkhorn_vae_corrected(
    model: SinkhornVAE,
    dataloader: DataLoader,
    device: torch.device,
    num_epochs: int = 200,
    lr: float = 1e-3,
    beta: float = 1.0,
    beta_warmup: int = 50,
    free_bits: float = 0.0,
    lam: float = 0.05,
    tau_init: float = 1.0,
    tau_min: float = 0.1,
    tau_decay: float = 0.98,
    use_gumbel: bool = True,
) -> List[Dict[str, float]]:
    """Train SinkhornVAE with corrected loss, free bits, and KL warmup.

    Handles tau annealing, Gumbel noise, lambda schedule, and permutation
    entropy internally. Uses corrected reconstruction loss (sum over features
    per sample, mean over batch).
    """
    # Separate lr groups for arrangement vs VAE params
    arrangement_params = [model.feature_embed, model.grid_embed]
    arr_ids = {id(p) for p in arrangement_params}
    vae_params = [p for p in model.parameters() if id(p) not in arr_ids]
    optimizer = torch.optim.Adam([
        {"params": vae_params, "lr": lr},
        {"params": arrangement_params, "lr": lr},
    ])

    tau = tau_init
    history: List[Dict[str, float]] = []

    for epoch in range(num_epochs):
        model.train()
        epoch_losses: Dict[str, float] = {}

        # Beta warmup
        if beta_warmup > 0 and epoch < beta_warmup:
            current_beta = beta * (epoch + 1) / beta_warmup
        else:
            current_beta = beta

        # Lambda schedule: ramp from ~0 to lam as tau decreases
        tau_range = tau_init - tau_min
        if tau_range > 0:
            current_lam = lam * (1.0 - (tau - tau_min) / tau_range)
        else:
            current_lam = lam
        current_lam = max(0.0, min(lam, current_lam))

        for batch in dataloader:
            x = batch[0].to(device)
            I, I_hat, mu, log_var, P = model(x, tau=tau, use_gumbel=use_gumbel)

            # Corrected masked recon: sum over valid pixels per sample, mean over batch
            mask = model.recon_mask
            diff_sq = (I_hat - I) ** 2
            recon_loss = (diff_sq * mask).sum(dim=(1, 2, 3)).mean()

            # KL with free bits
            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())  # [B, K]
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl_loss = kl_per_dim.sum(dim=1).mean()

            # Permutation entropy regularization
            perm_reg = -(P * torch.log(P + EPSILON)).sum() / P.shape[0]

            total_loss = recon_loss + current_beta * kl_loss + current_lam * perm_reg

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            for k, v in {
                "total": total_loss, "recon": recon_loss,
                "kl": kl_loss, "perm_reg": perm_reg,
            }.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v.item()

        # Tau decay
        tau = max(tau_min, tau * tau_decay)

        n_batches = len(dataloader)
        avg = {k: v / n_batches for k, v in epoch_losses.items()}
        history.append(avg)

        if (epoch + 1) % 10 == 0:
            print(
                f"  [Sinkhorn] Epoch {epoch + 1}/{num_epochs} | "
                f"tau={tau:.4f} | beta={current_beta:.4f} | "
                f"recon={avg['recon']:.4f} | kl={avg['kl']:.4f}"
            )

    model.harden_permutation()
    return history


# ===================================================================
# Latent extraction
# ===================================================================


@torch.no_grad()
def extract_latent_mlp(
    model: MLPVAE,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract mu and log_var from MLPVAE."""
    model.eval()
    all_mu, all_logvar = [], []
    for batch in dataloader:
        x = batch[0].to(device)
        mu, log_var = model.encode(x)
        all_mu.append(mu.cpu().numpy())
        all_logvar.append(log_var.cpu().numpy())
    return np.concatenate(all_mu), np.concatenate(all_logvar)


@torch.no_grad()
def extract_latent_conv(
    model: FixedArrangementVAE,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract mu and log_var from FixedArrangementVAE."""
    model.eval()
    all_mu, all_logvar = [], []
    for batch in dataloader:
        x = batch[0].to(device)
        _, _, mu, log_var = model(x)
        all_mu.append(mu.cpu().numpy())
        all_logvar.append(log_var.cpu().numpy())
    return np.concatenate(all_mu), np.concatenate(all_logvar)


@torch.no_grad()
def extract_latent_mixing(
    model: MixingVAE,
    dataloader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract mu and log_var from MixingVAE."""
    model.eval()
    all_mu, all_logvar = [], []
    for batch in dataloader:
        x = batch[0].to(device)
        _, _, mu, log_var = model(x)
        all_mu.append(mu.cpu().numpy())
        all_logvar.append(log_var.cpu().numpy())
    return np.concatenate(all_mu), np.concatenate(all_logvar)


@torch.no_grad()
def extract_latent_sinkhorn(
    model: SinkhornVAE,
    dataloader: DataLoader,
    device: torch.device,
    tau: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract mu and log_var from SinkhornVAE."""
    model.eval()
    all_mu, all_logvar = [], []
    for batch in dataloader:
        x = batch[0].to(device)
        _, _, mu, log_var, _ = model(x, tau=tau, use_gumbel=False)
        all_mu.append(mu.cpu().numpy())
        all_logvar.append(log_var.cpu().numpy())
    return np.concatenate(all_mu), np.concatenate(all_logvar)


# ===================================================================
# Evaluation
# ===================================================================


def evaluate_reconstruction_mlp(
    model: MLPVAE,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Per-feature MSE on test set for MLPVAE."""
    model.eval()
    mse_sum = 0.0
    n_samples = 0
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            x_hat, _, _ = model(x)
            mse_sum += ((x_hat - x) ** 2).sum().item()
            n_samples += x.shape[0]
    return mse_sum / (n_samples * model.N)


def evaluate_reconstruction_conv(
    model: FixedArrangementVAE,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Per-feature MSE on test set for FixedArrangementVAE."""
    model.eval()
    mask = model.recon_mask
    n_valid = mask.sum().item()
    mse_sum = 0.0
    n_samples = 0
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            I, I_hat, _, _ = model(x)
            mse_sum += ((I_hat - I) ** 2 * mask).sum().item()
            n_samples += x.shape[0]
    return mse_sum / (n_samples * n_valid)


def evaluate_reconstruction_mixing(
    model: MixingVAE,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Per-feature MSE on test set for MixingVAE."""
    model.eval()
    mask = model.recon_mask
    n_valid = mask.sum().item()
    mse_sum = 0.0
    n_samples = 0
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            I, I_hat, _, _ = model(x)
            mse_sum += ((I_hat - I) ** 2 * mask).sum().item()
            n_samples += x.shape[0]
    return mse_sum / (n_samples * n_valid)


def evaluate_reconstruction_sinkhorn(
    model: SinkhornVAE,
    dataloader: DataLoader,
    device: torch.device,
    tau: float = 0.1,
) -> float:
    """Per-feature MSE on test set for SinkhornVAE."""
    model.eval()
    mask = model.recon_mask
    n_valid = mask.sum().item()
    mse_sum = 0.0
    n_samples = 0
    with torch.no_grad():
        for batch in dataloader:
            x = batch[0].to(device)
            I, I_hat, _, _, _ = model(x, tau=tau, use_gumbel=False)
            mse_sum += ((I_hat - I) ** 2 * mask).sum().item()
            n_samples += x.shape[0]
    return mse_sum / (n_samples * n_valid)


def evaluate_latent_quality(z: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Evaluate latent representation quality via clustering metrics.

    Metrics:
        silhouette: Silhouette score (higher = better-separated clusters)
        ari: Adjusted Rand Index of k-means vs true labels
        calinski_harabasz: Calinski-Harabasz index
    """
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score, silhouette_score

    n_classes = len(np.unique(labels))

    sil = silhouette_score(z, labels)

    km = KMeans(n_clusters=n_classes, random_state=42, n_init=10)
    km_labels = km.fit_predict(z)
    ari = adjusted_rand_score(labels, km_labels)

    ch = calinski_harabasz_score(z, labels)

    return {
        "silhouette": float(sil),
        "ari": float(ari),
        "calinski_harabasz": float(ch),
    }


def count_active_dims(z: np.ndarray, threshold: float = 0.01) -> int:
    """Count latent dims with var(mu) > threshold across samples."""
    return int((z.var(axis=0) > threshold).sum())


# ===================================================================
# Main
# ===================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Corrected VAE comparison: MLP-VAE + Conv conditions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--latent_dim", type=int, default=32)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--beta_warmup", type=int, default=50)
    parser.add_argument("--free_bits", type=float, default=0.25,
                        help="Free bits per latent dim (nats). Prevents individual dim collapse.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results/vae_comparison")
    parser.add_argument("--device", type=str, default="auto")
    # Sinkhorn-specific
    parser.add_argument("--lam", type=float, default=0.05,
                        help="Permutation entropy weight for Sinkhorn conditions.")
    parser.add_argument("--tau_init", type=float, default=1.0)
    parser.add_argument("--tau_min", type=float, default=0.1)
    parser.add_argument("--tau_decay", type=float, default=0.98)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Device
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}")

    # Load data
    print("\nLoading pbmc3k ...")
    data = load_pbmc3k(n_top_genes=2000, seed=args.seed, batch_size=args.batch_size)
    N = data["n_features"]
    labels = data["labels"]
    train_loader = data["train_loader"]
    test_loader = data["test_loader"]

    # Build combined loader (train+test, no shuffle) for latent extraction
    all_X = np.concatenate([
        data["train_loader"].dataset.tensors[0].numpy(),
        data["test_loader"].dataset.tensors[0].numpy(),
    ], axis=0)
    all_labels = np.concatenate([
        labels[data["splits"]["train"]],
        labels[data["splits"]["test"]],
    ], axis=0)
    all_loader = DataLoader(
        TensorDataset(torch.from_numpy(all_X)),
        batch_size=args.batch_size,
        shuffle=False,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict] = {}
    grid_H, grid_W = choose_grid_size(N)

    print(f"\nSettings: beta={args.beta}, beta_warmup={args.beta_warmup}, "
          f"free_bits={args.free_bits}, epochs={args.epochs}")
    print(f"Grid: {grid_H}x{grid_W} = {grid_H * grid_W} (N={N}, pad={grid_H * grid_W - N})")

    # ==================================================================
    # Condition 1: MLP-VAE (strong baseline)
    # ==================================================================
    print(f"\n{'=' * 60}")
    print(f"  MLP-VAE (N={N}, latent={args.latent_dim})")
    print(f"{'=' * 60}")

    torch.manual_seed(args.seed)
    mlp_model = MLPVAE(N=N, latent_dim=args.latent_dim).to(device)
    t0 = time.time()
    mlp_history = train_mlp_vae(
        mlp_model, train_loader, device,
        num_epochs=args.epochs, lr=args.lr, beta=args.beta,
        beta_warmup=args.beta_warmup, free_bits=args.free_bits,
    )
    mlp_time = time.time() - t0

    mlp_mse = evaluate_reconstruction_mlp(mlp_model, test_loader, device)
    z_mlp, _ = extract_latent_mlp(mlp_model, all_loader, device)
    mlp_latent = evaluate_latent_quality(z_mlp, all_labels)
    mlp_active = count_active_dims(z_mlp)

    results["MLP-VAE"] = {
        "mse": mlp_mse,
        "final_kl": mlp_history[-1]["kl"],
        "active_dims": mlp_active,
        **mlp_latent,
        "wall_time_sec": mlp_time,
    }
    torch.save(mlp_model.state_dict(), str(output_dir / "mlp_vae.pt"))

    print(f"\n  MLP-VAE: MSE={mlp_mse:.6f}, KL={mlp_history[-1]['kl']:.2f}, "
          f"Active={mlp_active}/{args.latent_dim}, Sil={mlp_latent['silhouette']:.4f}, "
          f"ARI={mlp_latent['ari']:.4f}")

    # ==================================================================
    # Condition 2: Conv-B0 (hard random perm → Conv)
    # ==================================================================
    print(f"\n{'=' * 60}")
    print(f"  Conv-B0 (random perm, grid={grid_H}x{grid_W})")
    print(f"{'=' * 60}")

    torch.manual_seed(args.seed)
    perm = random_arrangement(N, seed=args.seed)
    conv_b0 = FixedArrangementVAE(
        N=N, perm=perm, grid_H=grid_H, grid_W=grid_W,
        latent_dim=args.latent_dim, decoder_activation="sigmoid",
        base_channels=32,
    ).to(device)
    t0 = time.time()
    b0_history = train_conv_vae(
        conv_b0, train_loader, device,
        num_epochs=args.epochs, lr=args.lr, beta=args.beta,
        beta_warmup=args.beta_warmup, free_bits=args.free_bits,
    )
    b0_time = time.time() - t0

    b0_mse = evaluate_reconstruction_conv(conv_b0, test_loader, device)
    z_b0, _ = extract_latent_conv(conv_b0, all_loader, device)
    b0_latent = evaluate_latent_quality(z_b0, all_labels)
    b0_active = count_active_dims(z_b0)

    results["Conv-B0"] = {
        "mse": b0_mse,
        "final_kl": b0_history[-1]["kl"],
        "active_dims": b0_active,
        **b0_latent,
        "wall_time_sec": b0_time,
    }
    torch.save(conv_b0.state_dict(), str(output_dir / "conv_b0.pt"))

    print(f"\n  Conv-B0: MSE={b0_mse:.6f}, KL={b0_history[-1]['kl']:.2f}, "
          f"Active={b0_active}/{args.latent_dim}, Sil={b0_latent['silhouette']:.4f}, "
          f"ARI={b0_latent['ari']:.4f}")

    # ==================================================================
    # Condition 3: Conv-C0 (identity mixing — natural feature order)
    # ==================================================================
    print(f"\n{'=' * 60}")
    print(f"  Conv-C0 (identity, no mixing)")
    print(f"{'=' * 60}")

    torch.manual_seed(args.seed)
    conv_c0 = MixingVAE(
        N, "identity", latent_dim=args.latent_dim,
        base_channels=32,
    ).to(device)
    t0 = time.time()
    c0_history = train_mixing_vae_corrected(
        conv_c0, train_loader, device,
        num_epochs=args.epochs, lr=args.lr, beta=args.beta,
        beta_warmup=args.beta_warmup, free_bits=args.free_bits,
    )
    c0_time = time.time() - t0

    c0_mse = evaluate_reconstruction_mixing(conv_c0, test_loader, device)
    z_c0, _ = extract_latent_mixing(conv_c0, all_loader, device)
    c0_latent = evaluate_latent_quality(z_c0, all_labels)
    c0_active = count_active_dims(z_c0)

    results["Conv-C0"] = {
        "mse": c0_mse,
        "final_kl": c0_history[-1]["kl"],
        "active_dims": c0_active,
        **c0_latent,
        "wall_time_sec": c0_time,
    }
    torch.save(conv_c0.state_dict(), str(output_dir / "conv_c0.pt"))

    print(f"\n  Conv-C0: MSE={c0_mse:.6f}, KL={c0_history[-1]['kl']:.2f}, "
          f"Active={c0_active}/{args.latent_dim}, Sil={c0_latent['silhouette']:.4f}, "
          f"ARI={c0_latent['ari']:.4f}")

    # ==================================================================
    # Condition 4: Conv-C2 (Sinkhorn with tau annealing)
    # ==================================================================
    print(f"\n{'=' * 60}")
    print(f"  Conv-C2 (Sinkhorn, tau anneal {args.tau_init}→{args.tau_min})")
    print(f"{'=' * 60}")

    torch.manual_seed(args.seed)
    conv_c2 = SinkhornVAE(
        N=N, d=64, latent_dim=args.latent_dim,
        num_sinkhorn_iters=10, decoder_activation="sigmoid",
        affinity_scale=1.0, base_channels=32,
    ).to(device)
    # Random init (scale=1.0)
    with torch.no_grad():
        conv_c2.feature_embed.data.normal_(0, 1.0)
        conv_c2.grid_embed.data.normal_(0, 1.0)

    t0 = time.time()
    c2_history = train_sinkhorn_vae_corrected(
        conv_c2, train_loader, device,
        num_epochs=args.epochs, lr=args.lr, beta=args.beta,
        beta_warmup=args.beta_warmup, free_bits=args.free_bits,
        lam=args.lam, tau_init=args.tau_init, tau_min=args.tau_min,
        tau_decay=args.tau_decay, use_gumbel=True,
    )
    c2_time = time.time() - t0

    c2_mse = evaluate_reconstruction_sinkhorn(conv_c2, test_loader, device, tau=args.tau_min)
    z_c2, _ = extract_latent_sinkhorn(conv_c2, all_loader, device, tau=args.tau_min)
    c2_latent = evaluate_latent_quality(z_c2, all_labels)
    c2_active = count_active_dims(z_c2)

    results["Conv-C2"] = {
        "mse": c2_mse,
        "final_kl": c2_history[-1]["kl"],
        "active_dims": c2_active,
        **c2_latent,
        "wall_time_sec": c2_time,
    }
    torch.save(conv_c2.state_dict(), str(output_dir / "conv_c2.pt"))

    print(f"\n  Conv-C2: MSE={c2_mse:.6f}, KL={c2_history[-1]['kl']:.2f}, "
          f"Active={c2_active}/{args.latent_dim}, Sil={c2_latent['silhouette']:.4f}, "
          f"ARI={c2_latent['ari']:.4f}")

    # ==================================================================
    # Condition 5: Conv-C5 (Sinkhorn, fixed tau=1.0)
    # ==================================================================
    print(f"\n{'=' * 60}")
    print(f"  Conv-C5 (Sinkhorn, fixed tau=1.0)")
    print(f"{'=' * 60}")

    torch.manual_seed(args.seed)
    conv_c5 = SinkhornVAE(
        N=N, d=64, latent_dim=args.latent_dim,
        num_sinkhorn_iters=10, decoder_activation="sigmoid",
        affinity_scale=1.0, base_channels=32,
    ).to(device)
    with torch.no_grad():
        conv_c5.feature_embed.data.normal_(0, 1.0)
        conv_c5.grid_embed.data.normal_(0, 1.0)

    t0 = time.time()
    c5_history = train_sinkhorn_vae_corrected(
        conv_c5, train_loader, device,
        num_epochs=args.epochs, lr=args.lr, beta=args.beta,
        beta_warmup=args.beta_warmup, free_bits=args.free_bits,
        lam=args.lam, tau_init=1.0, tau_min=1.0, tau_decay=1.0,
        use_gumbel=True,
    )
    c5_time = time.time() - t0

    c5_mse = evaluate_reconstruction_sinkhorn(conv_c5, test_loader, device, tau=1.0)
    z_c5, _ = extract_latent_sinkhorn(conv_c5, all_loader, device, tau=1.0)
    c5_latent = evaluate_latent_quality(z_c5, all_labels)
    c5_active = count_active_dims(z_c5)

    results["Conv-C5"] = {
        "mse": c5_mse,
        "final_kl": c5_history[-1]["kl"],
        "active_dims": c5_active,
        **c5_latent,
        "wall_time_sec": c5_time,
    }
    torch.save(conv_c5.state_dict(), str(output_dir / "conv_c5.pt"))

    print(f"\n  Conv-C5: MSE={c5_mse:.6f}, KL={c5_history[-1]['kl']:.2f}, "
          f"Active={c5_active}/{args.latent_dim}, Sil={c5_latent['silhouette']:.4f}, "
          f"ARI={c5_latent['ari']:.4f}")

    # ==================================================================
    # Summary table
    # ==================================================================
    print(f"\n{'=' * 90}")
    print("  SUMMARY: Corrected VAE Comparison (pbmc3k, 2000 HVGs)")
    print(f"{'=' * 90}")
    header = (
        f"{'Condition':>12} | {'MSE':>8} | {'KL':>7} | {'Active':>6} | "
        f"{'Sil':>7} | {'ARI':>7} | {'CH':>10} | {'Time':>6}"
    )
    print(header)
    print("-" * 90)
    for cond, met in results.items():
        print(
            f"{cond:>12} | {met['mse']:>8.5f} | {met['final_kl']:>7.2f} | "
            f"{met['active_dims']:>6d} | {met['silhouette']:>7.4f} | "
            f"{met['ari']:>7.4f} | {met['calinski_harabasz']:>10.1f} | "
            f"{met['wall_time_sec']:>5.0f}s"
        )
    print(f"{'=' * 90}")

    # Save results
    results_path = output_dir / "results.json"
    with open(str(results_path), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")
    print(f"Models saved to {output_dir}/")


if __name__ == "__main__":
    main()
