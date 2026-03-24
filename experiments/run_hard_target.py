"""Experiment: Hard Target Training for SinkhornVAE.

Tests whether decoupling the reconstruction target (P_hard, detached) from
the encoder input (P_soft, differentiable) improves arrangement quality.

Current B5:  Loss = ||D(E(Reshape(P_soft^T x))) - Reshape(P_soft^T x)||²
Hard Target: Loss = ||D(E(Reshape(P_soft^T x))) - Reshape(sg(P_hard)^T x)||²

The hypothesis: in the current scheme, P_soft builds BOTH input and target,
so the model can minimise loss without learning a meaningful arrangement.
By using P_hard (detached) as target, gradients flow only through the input
path, forcing P_soft to converge toward P_hard and incentivising meaningful
spatial structure.

Conditions:
  B0:       Random arrangement baseline (FixedArrangementVAE)
  B5_orig:  Original SinkhornVAE (P_soft for both input and target)
  HT:       Hard target (P_soft input, P_hard target, updated every epoch)

Usage:
    python experiments/run_hard_target.py [--epochs 200] [--base_channels 32]
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
_EXP_DIR = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

from src.models.sinkhorn_vae import (
    SinkhornVAE,
    choose_grid_size,
    compute_loss,
)
from src.data.loaders import load_pbmc3k, load_mini_tms
from run_experiment import (
    FixedArrangementVAE,
    random_arrangement,
    train_fixed_vae,
    compute_feature_proximity,
    _get_train_data_numpy,
)


# ===================================================================
# Unified evaluation (MSE + KL + active dims)
# ===================================================================

@torch.no_grad()
def evaluate_comprehensive(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    is_sinkhorn: bool = False,
    tau: float = 0.1,
) -> Dict[str, float]:
    """Evaluate model with comprehensive metrics: MSE, KL, active latent dims.

    Args:
        model: SinkhornVAE or FixedArrangementVAE.
        dataloader: Test data loader.
        device: Torch device.
        is_sinkhorn: If True, call model(x, tau, use_gumbel=False).
        tau: Temperature for Sinkhorn evaluation (only if is_sinkhorn).

    Returns:
        Dict with mse, kl, active_dims, kl_per_dim.
    """
    model.eval()
    mask = model.recon_mask
    n_valid = mask.sum().item()

    all_mse = []
    all_kl_per_dim = []

    for batch in dataloader:
        x = batch[0].to(device)

        if is_sinkhorn:
            I, I_hat, mu, log_var, P = model(x, tau=tau, use_gumbel=False)
        else:
            I, I_hat, mu, log_var = model(x)

        # Masked MSE per sample
        diff = (I_hat - I) * mask
        mse = (diff ** 2).sum(dim=(1, 2, 3)) / n_valid  # [B]
        all_mse.append(mse)

        # KL per latent dimension: 0.5 * (mu^2 + exp(logvar) - logvar - 1)
        kl_per_dim = 0.5 * (mu ** 2 + log_var.exp() - log_var - 1)  # [B, K]
        all_kl_per_dim.append(kl_per_dim)

    all_mse_t = torch.cat(all_mse)
    all_kl_t = torch.cat(all_kl_per_dim, dim=0)  # [N_total, K]

    mean_kl_per_dim = all_kl_t.mean(dim=0)  # [K]
    total_kl = mean_kl_per_dim.sum().item()
    active_dims = int((mean_kl_per_dim > 0.01).sum().item())
    latent_dim = mean_kl_per_dim.shape[0]

    return {
        "mse": all_mse_t.mean().item(),
        "kl": total_kl,
        "active_dims": active_dims,
        "latent_dim": latent_dim,
    }


# ===================================================================
# Hard Target training loop
# ===================================================================

def train_hard_target(
    model: SinkhornVAE,
    dataloader: DataLoader,
    device: torch.device,
    num_epochs: int = 200,
    beta: float = 1.0,
    tau_init: float = 1.0,
    tau_min: float = 0.1,
    tau_decay: float = 0.98,
    use_gumbel: bool = True,
    lam_max: float = 0.05,
    optimizer: Optional[torch.optim.Optimizer] = None,
    p_hard_update_freq: int = 1,
) -> List[Dict[str, float]]:
    """Train SinkhornVAE with hard target (P_hard detached) reconstruction.

    Key difference from standard training:
        Standard: Loss = ||I_hat - I_soft||²    (I_soft from P_soft)
        Here:     Loss = ||I_hat - I_hard||²    (I_hard from sg(P_hard))

    I_hat is decoded from the encoder's representation of I_soft, so gradients
    flow through P_soft. But the target I_hard is detached, preventing the
    model from "cheating" by adjusting the target through P_soft.

    Args:
        model: SinkhornVAE.
        dataloader: Training data loader.
        device: Torch device.
        num_epochs: Number of epochs.
        beta: KL weight.
        tau_init: Initial Sinkhorn temperature.
        tau_min: Minimum temperature.
        tau_decay: Per-epoch decay factor.
        use_gumbel: Whether to use Gumbel noise.
        lam_max: Maximum entropy regularisation weight.
        optimizer: Pre-configured optimizer (or None for default).
        p_hard_update_freq: Update P_hard every N epochs.

    Returns:
        Training history (list of per-epoch loss dicts).
    """
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    tau = tau_init
    history: List[Dict[str, float]] = []
    N = model.N
    H, W = model.H, model.W
    mask = model.recon_mask

    P_hard: Optional[torch.Tensor] = None

    for epoch in range(num_epochs):
        model.train()

        # --- Update P_hard from current affinity ---
        if epoch % p_hard_update_freq == 0:
            t_hung = time.time()
            with torch.no_grad():
                M = model.compute_affinity()
                cost = -M.cpu().numpy()
                row_ind, col_ind = linear_sum_assignment(cost)
                P_hard = torch.zeros(N, N, device=device)
                P_hard[row_ind, col_ind] = 1.0
            if epoch == 0:
                print(f"  [HT] Hungarian solve: {time.time() - t_hung:.2f}s "
                      f"(N={N}, freq=every {p_hard_update_freq} epoch)")

        # --- Lambda schedule: ramp from ~0 to lam_max as tau decreases ---
        tau_range = tau_init - tau_min
        if tau_range > 0:
            current_lam = lam_max * (1.0 - (tau - tau_min) / tau_range)
        else:
            current_lam = lam_max
        current_lam = max(0.0, min(lam_max, current_lam))

        epoch_losses: Dict[str, float] = {}
        n_batches = 0

        for batch in dataloader:
            x = batch[0].to(device)

            # Forward: encoder sees I_soft (from P_soft)
            I_soft, I_hat, mu, log_var, P_soft = model(
                x, tau=tau, use_gumbel=use_gumbel,
            )

            # Build I_hard from P_hard (detached — no gradient flows here)
            assert P_hard is not None
            x_hard = x @ P_hard  # [B, N]
            if N < H * W:
                x_hard = F.pad(x_hard, (0, H * W - N))
            I_hard = x_hard.reshape(-1, 1, H, W)

            # Loss: target is I_hard instead of I_soft
            loss, loss_dict = compute_loss(
                I_hard, I_hat, mu, log_var, P_soft, mask,
                beta=beta, lam=current_lam,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v
            n_batches += 1

        # Temperature annealing
        tau = max(tau_min, tau * tau_decay)

        avg = {k: v / n_batches for k, v in epoch_losses.items()}
        history.append(avg)

        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                P_eval = model.sinkhorn(
                    model.compute_affinity(), tau=tau,
                    num_iters=model.num_sinkhorn_iters,
                )
                sparsity = P_eval.max(dim=1).values.mean().item()
            print(
                f"  [HT] Epoch {epoch + 1}/{num_epochs} | "
                f"tau={tau:.4f} | lam={current_lam:.4f} | "
                f"recon={avg['recon']:.6f} | kl={avg['kl']:.6f} | "
                f"perm_reg={avg.get('perm_reg', 0):.4f} | sparsity={sparsity:.4f}"
            )

    model.harden_permutation()
    print("  [HT] Training complete. Permutation hardened.")
    return history


# ===================================================================
# Condition runners
# ===================================================================

def make_sinkhorn_model(N: int, device: torch.device, base_channels: int = 32) -> SinkhornVAE:
    """Create a SinkhornVAE with standard hyperparameters."""
    model = SinkhornVAE(
        N=N, d=64, latent_dim=32,
        num_sinkhorn_iters=10,
        decoder_activation="sigmoid",
        affinity_scale=1.0,
        base_channels=base_channels,
    ).to(device)

    # Random init with scale=1.0 (best from Phase 2 hardening experiments)
    with torch.no_grad():
        model.feature_embed.data.normal_(0, 1.0)
        model.grid_embed.data.normal_(0, 1.0)
    print(f"  Random init (scale=1.0)")

    return model


def make_optimizer(model: SinkhornVAE, lr: float = 1e-3, perm_lr_factor: float = 1.0):
    """Create Adam optimizer with separate lr for arrangement params."""
    arrangement_params = [model.feature_embed, model.grid_embed]
    arr_ids = {id(p) for p in arrangement_params}
    vae_params = [p for p in model.parameters() if id(p) not in arr_ids]

    optimizer = torch.optim.Adam([
        {"params": vae_params, "lr": lr},
        {"params": arrangement_params, "lr": lr * perm_lr_factor},
    ])
    return optimizer


def run_b0(data: dict, device: torch.device, args) -> Dict:
    """Run B0: random arrangement baseline."""
    print("\n" + "=" * 60)
    print("  B0: Random arrangement (FixedArrangementVAE)")
    print("=" * 60)

    N = data["n_features"]
    H, W = choose_grid_size(N)

    torch.manual_seed(args.seed)
    perm = random_arrangement(N, seed=args.seed)

    model = FixedArrangementVAE(
        N=N, perm=perm, grid_H=H, grid_W=W,
        latent_dim=32, decoder_activation="sigmoid",
        base_channels=args.base_channels,
    ).to(device)

    t0 = time.time()
    history = train_fixed_vae(
        model, data["train_loader"], device,
        num_epochs=args.epochs, lr=1e-3, beta=1.0,
    )
    wall_time = time.time() - t0

    metrics = evaluate_comprehensive(model, data["test_loader"], device, is_sinkhorn=False)

    X_train = _get_train_data_numpy(data)
    metrics["feature_proximity"] = compute_feature_proximity(X_train, perm, H, W, k=10)
    metrics["wall_time"] = wall_time

    print(f"  B0: MSE={metrics['mse']:.6f}, KL={metrics['kl']:.6f}, "
          f"active_dims={metrics['active_dims']}/{metrics['latent_dim']}, "
          f"proximity={metrics['feature_proximity']:.2f}")

    return {"metrics": metrics, "history": history}


def run_b5_orig(data: dict, device: torch.device, args) -> Dict:
    """Run B5-orig: original SinkhornVAE (P_soft for both input and target)."""
    print("\n" + "=" * 60)
    print("  B5_orig: Original SinkhornVAE (soft target)")
    print("=" * 60)

    N = data["n_features"]
    H, W = choose_grid_size(N)

    torch.manual_seed(args.seed)
    model = make_sinkhorn_model(N, device, args.base_channels)
    optimizer = make_optimizer(model, lr=1e-3, perm_lr_factor=1.0)

    t0 = time.time()

    # Use the original train_sinkhorn_vae
    from src.models.sinkhorn_vae import train_sinkhorn_vae
    history = train_sinkhorn_vae(
        model=model,
        dataloader=data["train_loader"],
        device=device,
        num_epochs=args.epochs,
        lr=1e-3,
        beta=1.0,
        lam=0.01,
        tau_init=1.0,
        tau_min=0.1,
        tau_decay=0.98,
        use_gumbel=True,
        lam_schedule="tau_linear",
        lam_max=0.05,
        optimizer=optimizer,
    )
    wall_time = time.time() - t0

    metrics = evaluate_comprehensive(model, data["test_loader"], device, is_sinkhorn=True, tau=0.1)

    # Feature proximity from hardened permutation
    X_train = _get_train_data_numpy(data)
    perm_order = model.get_feature_order()
    metrics["feature_proximity"] = compute_feature_proximity(X_train, perm_order, H, W, k=10)

    # Permutation sparsity
    with torch.no_grad():
        M = model.compute_affinity()
        P_eval = model.sinkhorn(M, tau=0.1, num_iters=10, use_gumbel=False)
        metrics["perm_sparsity"] = P_eval.max(dim=1).values.mean().item()

    metrics["wall_time"] = wall_time

    print(f"  B5_orig: MSE={metrics['mse']:.6f}, KL={metrics['kl']:.6f}, "
          f"active_dims={metrics['active_dims']}/{metrics['latent_dim']}, "
          f"proximity={metrics['feature_proximity']:.2f}, "
          f"sparsity={metrics.get('perm_sparsity', 0):.4f}")

    return {"metrics": metrics, "history": history, "perm": perm_order}


def run_ht(data: dict, device: torch.device, args, update_freq: int = 1) -> Dict:
    """Run HT: Hard Target training."""
    label = f"HT_{update_freq}"
    print("\n" + "=" * 60)
    print(f"  {label}: Hard Target (P_hard updated every {update_freq} epoch)")
    print("=" * 60)

    N = data["n_features"]
    H, W = choose_grid_size(N)

    torch.manual_seed(args.seed)
    model = make_sinkhorn_model(N, device, args.base_channels)
    optimizer = make_optimizer(model, lr=1e-3, perm_lr_factor=1.0)

    t0 = time.time()
    history = train_hard_target(
        model=model,
        dataloader=data["train_loader"],
        device=device,
        num_epochs=args.epochs,
        beta=1.0,
        tau_init=1.0,
        tau_min=0.1,
        tau_decay=0.98,
        use_gumbel=True,
        lam_max=0.05,
        optimizer=optimizer,
        p_hard_update_freq=update_freq,
    )
    wall_time = time.time() - t0

    # Standard evaluation (I_soft as target, like all other methods)
    metrics = evaluate_comprehensive(model, data["test_loader"], device, is_sinkhorn=True, tau=0.1)

    # Feature proximity from hardened permutation
    X_train = _get_train_data_numpy(data)
    perm_order = model.get_feature_order()
    metrics["feature_proximity"] = compute_feature_proximity(X_train, perm_order, H, W, k=10)

    # Permutation sparsity
    with torch.no_grad():
        M = model.compute_affinity()
        P_eval = model.sinkhorn(M, tau=0.1, num_iters=10, use_gumbel=False)
        metrics["perm_sparsity"] = P_eval.max(dim=1).values.mean().item()

    metrics["wall_time"] = wall_time

    print(f"  {label}: MSE={metrics['mse']:.6f}, KL={metrics['kl']:.6f}, "
          f"active_dims={metrics['active_dims']}/{metrics['latent_dim']}, "
          f"proximity={metrics['feature_proximity']:.2f}, "
          f"sparsity={metrics.get('perm_sparsity', 0):.4f}")

    return {"metrics": metrics, "history": history, "perm": perm_order}


# ===================================================================
# Main
# ===================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hard Target Training Experiment",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs.")
    parser.add_argument("--base_channels", type=int, default=32, help="Conv-VAE base channels.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--dataset", type=str, default="pbmc3k",
                        choices=["pbmc3k", "mini-tms"])
    parser.add_argument("--conditions", type=str, default="all",
                        help="Comma-separated: B0,B5_orig,HT_1,HT_10 or 'all'")
    parser.add_argument("--output_dir", type=str, default="results/hard_target/")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    print(f"\nLoading dataset: {args.dataset} ...")
    if args.dataset == "mini-tms":
        data = load_mini_tms(n_top_genes=2000, seed=args.seed, batch_size=256)
    else:
        data = load_pbmc3k(n_top_genes=2000, seed=args.seed, batch_size=256)

    # Parse conditions
    if args.conditions == "all":
        run_conditions = {"B0", "B5_orig", "HT_1", "HT_10"}
    else:
        run_conditions = set(args.conditions.split(","))

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict] = {}

    # --- B0: Random baseline ---
    if "B0" in run_conditions:
        res = run_b0(data, device, args)
        results["B0"] = res["metrics"]

    # --- B5_orig: Original SinkhornVAE ---
    if "B5_orig" in run_conditions:
        res = run_b5_orig(data, device, args)
        results["B5_orig"] = res["metrics"]

    # --- HT_1: Hard target, P_hard updated every epoch ---
    if "HT_1" in run_conditions:
        res = run_ht(data, device, args, update_freq=1)
        results["HT_1"] = res["metrics"]

    # --- HT_10: Hard target, P_hard updated every 10 epochs ---
    if "HT_10" in run_conditions:
        res = run_ht(data, device, args, update_freq=10)
        results["HT_10"] = res["metrics"]

    # --- Summary table ---
    print("\n" + "=" * 80)
    print("  SUMMARY: Hard Target Experiment")
    print("=" * 80)
    header = (f"{'Condition':>12} | {'MSE':>10} | {'KL':>8} | "
              f"{'Active':>6} | {'Proximity':>9} | {'Sparsity':>8} | {'Time':>6}")
    print(header)
    print("-" * 80)

    b0_mse = results.get("B0", {}).get("mse", None)

    for cond, met in results.items():
        mse = met["mse"]
        kl = met.get("kl", 0)
        active = met.get("active_dims", "-")
        latent = met.get("latent_dim", 32)
        prox = met.get("feature_proximity", "-")
        spar = met.get("perm_sparsity", "-")
        wt = met.get("wall_time", 0)

        pct = f"({(mse / b0_mse - 1) * 100:+.1f}%)" if b0_mse else ""
        prox_s = f"{prox:.2f}" if isinstance(prox, float) else str(prox)
        spar_s = f"{spar:.4f}" if isinstance(spar, float) else str(spar)
        active_s = f"{active}/{latent}"

        print(f"{cond:>12} | {mse:.6f} {pct:>8} | {kl:.4f} | "
              f"{active_s:>6} | {prox_s:>9} | {spar_s:>8} | {wt:.0f}s")

    # Save results
    # Clean up for JSON serialization
    def _clean(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    clean_results = {}
    for cond, met in results.items():
        clean_results[cond] = {k: _clean(v) for k, v in met.items()}

    save_data = {
        "dataset": args.dataset,
        "epochs": args.epochs,
        "base_channels": args.base_channels,
        "seed": args.seed,
        "conditions": clean_results,
    }

    with open(outdir / "results.json", "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nResults saved to {outdir / 'results.json'}")


if __name__ == "__main__":
    main()
