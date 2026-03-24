"""Experiment 2: Soft Mixing Ablation Study.

Tests whether B5's MSE advantage comes from the doubly stochastic (DS)
constraint, learnability, or temperature annealing of the mixing layer.

Five conditions, all using the same Conv-VAE (bc=32) on pbmc3k, 200 epochs:

| Cond | Mixing Layer          | Constraint       | Learnable |
|------|-----------------------|------------------|-----------|
| C0   | Identity (no mixing)  | --               | No        |
| C1   | Fixed random DS       | DS               | No        |
| C2   | Sinkhorn (B5)         | DS + Gumbel + τ  | Yes       |
| C3   | Free linear W         | None             | Yes       |
| C4   | Row-softmax linear    | Row-stochastic   | Yes       |
| C5   | Sinkhorn, no anneal   | DS + Gumbel      | Yes (τ=1) |

Usage:
    python experiments/run_mixing_ablation.py [--epochs 200] [--base_channels 32]
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_torch
from torch.utils.data import DataLoader

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.sinkhorn_vae import (
    Encoder,
    Decoder,
    SinkhornVAE,
    choose_grid_size,
    train_sinkhorn_vae,
    EPSILON,
)
from src.data.loaders import load_pbmc3k, load_mini_tms


# ===================================================================
# Mixing VAE: VAE with configurable mixing layer
# ===================================================================


class MixingVAE(nn.Module):
    """Conv-VAE with a configurable feature mixing layer before the encoder.

    The mixing layer transforms x [B, N] -> x_mixed [B, N] before placing
    onto the 2D grid. Different mixing strategies are tested to understand
    what property of B5's soft Sinkhorn permutation provides its advantage.

    Mixing modes:
        'identity': x_mixed = x (no mixing). Equivalent to B0 random baseline.
        'fixed_ds': x_mixed = x @ P_fixed, where P_fixed is a fixed random DS matrix.
        'free_linear': x_mixed = x @ W, where W is a free learnable [N, N] matrix.
        'row_softmax': x_mixed = x @ softmax(W, dim=0), row-stochastic but not DS.

    Note: Sinkhorn mixing (C2/C5) uses the existing SinkhornVAE directly.
    """

    def __init__(
        self,
        N: int,
        mixing_mode: Literal["identity", "fixed_ds", "free_linear", "row_softmax"],
        latent_dim: int = 32,
        decoder_activation: Literal["sigmoid", "identity"] = "sigmoid",
        base_channels: int = 32,
        seed: int = 42,
    ) -> None:
        super().__init__()
        self.recon_mask: torch.Tensor
        self.N = N
        self.mixing_mode = mixing_mode
        self.H, self.W = choose_grid_size(N)

        # Mixing layer
        if mixing_mode == "identity":
            pass  # No parameters
        elif mixing_mode == "fixed_ds":
            # Generate a sparse random doubly stochastic matrix.
            # Use few Sinkhorn iterations on exp(scale * randn) to get a
            # non-uniform DS matrix. High scale + few iters = sparse.
            rng = np.random.RandomState(seed)
            K = np.exp(5.0 * rng.randn(N, N))  # scale=5 for moderate sparsity
            for _ in range(20):  # 20 iters: converges to DS but stays non-uniform
                K = K / K.sum(axis=1, keepdims=True)
                K = K / K.sum(axis=0, keepdims=True)
            row_entropy = -(K * np.log(K + 1e-12)).sum(axis=1).mean()
            print(f"  Fixed DS matrix: row_entropy={row_entropy:.2f} "
                  f"(uniform={np.log(N):.2f}, permutation=0)")
            self.register_buffer("P_fixed", torch.from_numpy(K).float())
        elif mixing_mode == "free_linear":
            # Unconstrained learnable mixing matrix
            self.mix_W = nn.Parameter(torch.eye(N) + torch.randn(N, N) * 0.01)
        elif mixing_mode == "row_softmax":
            # Learnable matrix with row-softmax constraint (row-stochastic)
            # Initialize near identity: logits for identity should be large on diagonal
            logits = torch.zeros(N, N)
            logits.fill_diagonal_(5.0)  # softmax(5, 0, ..., 0) ≈ 0.99 on diag
            self.mix_logits = nn.Parameter(logits)
        else:
            raise ValueError(f"Unknown mixing_mode: {mixing_mode}")

        # Encoder / Decoder
        self.encoder = Encoder(self.H, self.W, latent_dim, base_channels)
        self.decoder = Decoder(self.H, self.W, latent_dim, decoder_activation, base_channels)

        # Valid-pixel mask
        mask = torch.zeros(1, 1, self.H, self.W)
        for i in range(N):
            r, c = divmod(i, self.W)
            mask[0, 0, r, c] = 1.0
        self.register_buffer("recon_mask", mask)

        n_params = sum(p.numel() for p in self.parameters())
        print(
            f"MixingVAE({mixing_mode}): N={N}, grid={self.H}x{self.W}, "
            f"base_ch={base_channels}, params={n_params:,}"
        )

    def get_mixing_matrix(self) -> Optional[torch.Tensor]:
        """Return the effective mixing matrix for analysis. [N, N]."""
        if self.mixing_mode == "identity":
            return torch.eye(self.N, device=next(self.parameters()).device)
        elif self.mixing_mode == "fixed_ds":
            return self.P_fixed  # type: ignore[has-type]
        elif self.mixing_mode == "free_linear":
            return self.mix_W
        elif self.mixing_mode == "row_softmax":
            return torch.softmax(self.mix_logits, dim=0)  # softmax over input dim (columns)
        return None

    def reparameterize(self, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        return mu + std * torch.randn_like(std)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass: mix -> pad -> reshape -> encode -> decode.

        Returns: (I, I_hat, mu, log_var)
        """
        # Apply mixing
        if self.mixing_mode == "identity":
            x_mixed = x
        elif self.mixing_mode == "fixed_ds":
            x_mixed = x @ self.P_fixed  # type: ignore[has-type]
        elif self.mixing_mode == "free_linear":
            x_mixed = x @ self.mix_W
        elif self.mixing_mode == "row_softmax":
            P = torch.softmax(self.mix_logits, dim=0)
            x_mixed = x @ P
        else:
            x_mixed = x

        # Pad to grid
        if self.N < self.H * self.W:
            x_mixed = F_torch.pad(x_mixed, (0, self.H * self.W - self.N))

        # Reshape to image
        I = x_mixed.reshape(-1, 1, self.H, self.W)

        # VAE
        mu, log_var = self.encoder(I)
        z = self.reparameterize(mu, log_var)
        I_hat = self.decoder(z)

        return I, I_hat, mu, log_var


def train_mixing_vae(
    model: MixingVAE,
    dataloader: DataLoader,
    device: torch.device,
    num_epochs: int = 200,
    lr: float = 1e-3,
    beta: float = 1.0,
) -> List[Dict[str, float]]:
    """Train a MixingVAE. Same loss as FixedArrangementVAE (recon + KL)."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: List[Dict[str, float]] = []
    mask = model.recon_mask

    for epoch in range(num_epochs):
        model.train()
        epoch_losses: Dict[str, float] = {}

        for batch in dataloader:
            x = batch[0].to(device)
            I, I_hat, mu, log_var = model(x)

            diff_sq = (I_hat - I) ** 2
            recon_loss = (diff_sq * mask).sum(dim=(1, 2, 3)).mean()
            kl_loss = -0.5 * torch.mean(
                torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1)
            )
            total_loss = recon_loss + beta * kl_loss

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
                f"recon={avg['recon']:.4f} | kl={avg['kl']:.4f}"
            )

    return history


@torch.no_grad()
def evaluate_mixing_vae(
    model: MixingVAE,
    dataloader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate a MixingVAE on test data."""
    model.eval()
    mask = model.recon_mask
    N = model.N
    n_valid = mask.sum().item()

    all_mse = []
    all_mae = []

    for batch in dataloader:
        x = batch[0].to(device)
        I, I_hat, mu, log_var = model(x)

        diff = (I_hat - I) * mask
        mse = (diff ** 2).sum(dim=(1, 2, 3)) / n_valid
        mae = diff.abs().sum(dim=(1, 2, 3)) / n_valid
        all_mse.append(mse)
        all_mae.append(mae)

    all_mse_t = torch.cat(all_mse)
    all_mae_t = torch.cat(all_mae)

    # Mixing matrix analysis
    metrics: Dict[str, float] = {
        "mse": all_mse_t.mean().item(),
        "mae": all_mae_t.mean().item(),
    }

    # Effective rank analysis
    M = model.get_mixing_matrix()
    if M is not None:
        M_np = M.detach().cpu().float().numpy()
        svs = np.linalg.svd(M_np, compute_uv=False)
        svs = svs / (svs[0] + 1e-12)  # Normalize by max singular value
        eff_rank_01 = int((svs > 0.01).sum())
        eff_rank_10 = int((svs > 0.10).sum())
        metrics["effective_rank_01"] = float(eff_rank_01)
        metrics["effective_rank_10"] = float(eff_rank_10)
        metrics["sv_max"] = float(svs[0])
        metrics["sv_median"] = float(np.median(svs))
        metrics["sv_min"] = float(svs[-1])

        # Frobenius distance from identity
        I_mat = np.eye(N)
        metrics["frob_dist_identity"] = float(np.linalg.norm(M_np - I_mat, 'fro'))

        # Row sum and column sum statistics (check constraints)
        metrics["row_sum_mean"] = float(M_np.sum(axis=1).mean())
        metrics["col_sum_mean"] = float(M_np.sum(axis=0).mean())
        metrics["row_sum_std"] = float(M_np.sum(axis=1).std())
        metrics["col_sum_std"] = float(M_np.sum(axis=0).std())

    return metrics


def run_sinkhorn_condition(
    data: dict,
    device: torch.device,
    num_epochs: int,
    base_channels: int,
    fixed_tau: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, float]:
    """Run C2 (Sinkhorn with annealing) or C5 (Sinkhorn, fixed tau).

    Reuses SinkhornVAE and its training loop.
    """
    N = data["n_features"]
    train_loader = data["train_loader"]
    test_loader = data["test_loader"]

    tau_init = 1.0
    tau_min = 0.1 if fixed_tau is None else fixed_tau
    tau_decay = 0.98 if fixed_tau is None else 1.0  # no decay if fixed

    model = SinkhornVAE(
        N=N, d=64, latent_dim=32,
        num_sinkhorn_iters=10,
        decoder_activation="sigmoid",
        affinity_scale=1.0,
        base_channels=base_channels,
    ).to(device)

    # Random init with scale=1.0 (best from Phase 2)
    with torch.no_grad():
        model.feature_embed.data.normal_(0, 1.0)
        model.grid_embed.data.normal_(0, 1.0)

    # Separate lr groups
    arrangement_params = [model.feature_embed, model.grid_embed]
    arr_ids = {id(p) for p in arrangement_params}
    vae_params = [p for p in model.parameters() if id(p) not in arr_ids]

    optimizer = torch.optim.Adam([
        {"params": vae_params, "lr": 1e-3},
        {"params": arrangement_params, "lr": 1e-3},  # perm_lr_factor=1.0
    ])

    label = "C2_sinkhorn" if fixed_tau is None else "C5_sinkhorn_notau"

    # Training loop
    tau = tau_init
    for epoch in range(num_epochs):
        model.train()
        epoch_recon = 0.0
        epoch_kl = 0.0
        n_batches = 0

        # Lambda schedule: ramp from ~0 to lam_max as tau decreases
        lam = 0.05 * (1.0 - (tau - tau_min) / (tau_init - tau_min + 1e-12))
        lam = max(0.0, min(0.05, lam))

        use_gumbel = True

        for batch in train_loader:
            x = batch[0].to(device)
            I, I_hat, mu, log_var, P = model(x, tau=tau, use_gumbel=use_gumbel)

            from src.models.sinkhorn_vae import compute_loss
            total_loss, loss_dict = compute_loss(
                I, I_hat, mu, log_var, P, model.recon_mask,
                beta=1.0, lam=lam,
            )

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_recon += loss_dict["recon"]
            epoch_kl += loss_dict["kl"]
            n_batches += 1

        epoch_recon /= n_batches
        epoch_kl /= n_batches

        # Tau decay
        tau = max(tau_min, tau * tau_decay)

        if (epoch + 1) % 10 == 0:
            print(
                f"  [{label}] Epoch {epoch + 1}/{num_epochs} | "
                f"tau={tau:.4f} | recon={epoch_recon:.4f} | kl={epoch_kl:.4f}"
            )

    # Evaluate
    model.eval()
    mask = model.recon_mask
    n_valid = mask.sum().item()
    all_mse = []

    with torch.no_grad():
        for batch in test_loader:
            x = batch[0].to(device)
            I, I_hat, mu, log_var, P = model(x, tau=tau_min, use_gumbel=False)
            diff = (I_hat - I) * mask
            mse = (diff ** 2).sum(dim=(1, 2, 3)) / n_valid
            all_mse.append(mse)

    mse_val = torch.cat(all_mse).mean().item()

    # Analyze the mixing matrix (soft P at final tau)
    with torch.no_grad():
        M = model.compute_affinity()
        P_log = model.sinkhorn(M, tau=tau_min, num_iters=10, use_gumbel=False)
        P_mat = torch.exp(P_log)

    P_np = P_mat.detach().cpu().numpy()
    svs = np.linalg.svd(P_np, compute_uv=False)
    svs_norm = svs / (svs[0] + 1e-12)

    return {
        "mse": mse_val,
        "effective_rank_01": float((svs_norm > 0.01).sum()),
        "effective_rank_10": float((svs_norm > 0.10).sum()),
        "sv_max": float(svs_norm[0]),
        "sv_median": float(np.median(svs_norm)),
        "sv_min": float(svs_norm[-1]),
        "frob_dist_identity": float(np.linalg.norm(P_np - np.eye(N), 'fro')),
        "row_sum_mean": float(P_np.sum(axis=1).mean()),
        "col_sum_mean": float(P_np.sum(axis=0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Soft Mixing Ablation Study")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=str, default="pbmc3k",
                        choices=["pbmc3k", "mini-tms"])
    parser.add_argument("--conditions", type=str, default="all",
                        help="Comma-separated conditions: C0,C2,C3,C5 or 'all'")
    parser.add_argument("--output_dir", type=str, default="results/mixing_ablation/")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    if args.dataset == "mini-tms":
        data = load_mini_tms(n_top_genes=2000, seed=args.seed, batch_size=256)
    else:
        data = load_pbmc3k(n_top_genes=2000, seed=args.seed, batch_size=256)

    # Parse conditions
    if args.conditions == "all":
        run_conditions = {"C0", "C1", "C2", "C3", "C4", "C5"}
    else:
        run_conditions = set(args.conditions.split(","))
    N = data["n_features"]
    train_loader = data["train_loader"]
    test_loader = data["test_loader"]

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict[str, float]] = {}

    # ---------------------------------------------------------------
    # C0: Identity (no mixing) — equivalent to random arrangement
    # ---------------------------------------------------------------
    if "C0" in run_conditions:
        print("\n" + "=" * 60)
        print("  C0: Identity (no mixing)")
        print("=" * 60)
        torch.manual_seed(args.seed)
        model = MixingVAE(N, "identity", base_channels=args.base_channels).to(device)
        t0 = time.time()
        train_mixing_vae(model, train_loader, device, num_epochs=args.epochs)
        results["C0_identity"] = evaluate_mixing_vae(model, test_loader, device)
        results["C0_identity"]["wall_time"] = time.time() - t0
        print(f"  C0 MSE: {results['C0_identity']['mse']:.6f}")

    # ---------------------------------------------------------------
    # C1: Fixed random doubly stochastic matrix
    # ---------------------------------------------------------------
    if "C1" in run_conditions:
        print("\n" + "=" * 60)
        print("  C1: Fixed random DS matrix")
        print("=" * 60)
        torch.manual_seed(args.seed)
        model = MixingVAE(N, "fixed_ds", base_channels=args.base_channels, seed=args.seed).to(device)
        t0 = time.time()
        train_mixing_vae(model, train_loader, device, num_epochs=args.epochs)
        results["C1_fixed_ds"] = evaluate_mixing_vae(model, test_loader, device)
        results["C1_fixed_ds"]["wall_time"] = time.time() - t0
        print(f"  C1 MSE: {results['C1_fixed_ds']['mse']:.6f}")

    # ---------------------------------------------------------------
    # C2: Sinkhorn with temperature annealing (current B5)
    # ---------------------------------------------------------------
    if "C2" in run_conditions:
        print("\n" + "=" * 60)
        print("  C2: Sinkhorn with annealing (B5)")
        print("=" * 60)
        torch.manual_seed(args.seed)
        t0 = time.time()
        results["C2_sinkhorn"] = run_sinkhorn_condition(
            data, device, args.epochs, args.base_channels, fixed_tau=None, seed=args.seed,
        )
        results["C2_sinkhorn"]["wall_time"] = time.time() - t0
        print(f"  C2 MSE: {results['C2_sinkhorn']['mse']:.6f}")

    # ---------------------------------------------------------------
    # C3: Free learnable linear W (unconstrained)
    # ---------------------------------------------------------------
    if "C3" in run_conditions:
        print("\n" + "=" * 60)
        print("  C3: Free learnable linear W")
        print("=" * 60)
        torch.manual_seed(args.seed)
        model = MixingVAE(N, "free_linear", base_channels=args.base_channels).to(device)
        t0 = time.time()
        train_mixing_vae(model, train_loader, device, num_epochs=args.epochs)
        results["C3_free_linear"] = evaluate_mixing_vae(model, test_loader, device)
        results["C3_free_linear"]["wall_time"] = time.time() - t0
        print(f"  C3 MSE: {results['C3_free_linear']['mse']:.6f}")

    # ---------------------------------------------------------------
    # C4: Row-softmax learnable linear (row-stochastic, not DS)
    # ---------------------------------------------------------------
    if "C4" in run_conditions:
        print("\n" + "=" * 60)
        print("  C4: Row-softmax learnable linear")
        print("=" * 60)
        torch.manual_seed(args.seed)
        model = MixingVAE(N, "row_softmax", base_channels=args.base_channels).to(device)
        t0 = time.time()
        train_mixing_vae(model, train_loader, device, num_epochs=args.epochs)
        results["C4_row_softmax"] = evaluate_mixing_vae(model, test_loader, device)
        results["C4_row_softmax"]["wall_time"] = time.time() - t0
        print(f"  C4 MSE: {results['C4_row_softmax']['mse']:.6f}")

    # ---------------------------------------------------------------
    # C5: Sinkhorn with fixed tau=1.0 (no annealing)
    # ---------------------------------------------------------------
    if "C5" in run_conditions:
        print("\n" + "=" * 60)
        print("  C5: Sinkhorn, fixed tau=1.0 (no annealing)")
        print("=" * 60)
        torch.manual_seed(args.seed)
        t0 = time.time()
        results["C5_sinkhorn_notau"] = run_sinkhorn_condition(
            data, device, args.epochs, args.base_channels, fixed_tau=1.0, seed=args.seed,
        )
        results["C5_sinkhorn_notau"]["wall_time"] = time.time() - t0
        print(f"  C5 MSE: {results['C5_sinkhorn_notau']['mse']:.6f}")

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("  SUMMARY: Soft Mixing Ablation")
    print("=" * 60)
    print(f"{'Cond':>6} | {'MSE':>10} | {'EffRank(.01)':>12} | {'EffRank(.10)':>12} | {'Frob(I)':>8}")
    print("-" * 65)
    c0_mse = results["C0_identity"]["mse"]
    for cond, met in results.items():
        mse = met["mse"]
        er01 = met.get("effective_rank_01", "-")
        er10 = met.get("effective_rank_10", "-")
        frob = met.get("frob_dist_identity", "-")
        pct = (mse / c0_mse - 1) * 100
        er01_s = f"{er01:.0f}" if isinstance(er01, float) else str(er01)
        er10_s = f"{er10:.0f}" if isinstance(er10, float) else str(er10)
        frob_s = f"{frob:.2f}" if isinstance(frob, float) else str(frob)
        print(f"{cond:>6} | {mse:>10.6f} ({pct:+.1f}%) | {er01_s:>12} | {er10_s:>12} | {frob_s:>8}")

    # Save
    with open(outdir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {outdir / 'results.json'}")


if __name__ == "__main__":
    main()
