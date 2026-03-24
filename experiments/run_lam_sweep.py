"""Experiment: Sweep permutation entropy regularization weight (lam) for SinkhornVAE on pbmc3k.

The permutation entropy regularizer is:
    R(P) = -(1/N) * sum_ij P_ij log(P_ij)
which encourages one-hot (hard) permutations. The weight `lam` controls how
strongly we push P toward a hard permutation.

We sweep lam in {0.0, 0.01, 0.05, 0.1, 0.2, 0.5} with a tau-linear schedule
(lam ramps from 0 to lam_max as tau decreases from tau_init to tau_min).

Usage:
    python experiments/run_lam_sweep.py
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    silhouette_score,
)
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.sinkhorn_vae import SinkhornVAE, choose_grid_size, EPSILON
from src.data.loaders import load_pbmc3k
from experiments.run_experiment import compute_feature_proximity


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
EPOCHS = 200
LR = 1e-3
BETA = 1.0
BETA_WARMUP = 50
FREE_BITS = 0.25
LATENT_DIM = 32
BATCH_SIZE = 256
SEED = 42

# Sinkhorn parameters
D_EMBED = 64
TAU_INIT = 1.0
TAU_MIN = 0.1
TAU_DECAY = 0.98
USE_GUMBEL = True
AFFINITY_SCALE = 1.0
EMBED_INIT_SCALE = 1.0

# Lambda values to sweep
LAM_VALUES = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]

OUTPUT_DIR = Path("results/lam_sweep")


def train_one(
    lam_max: float,
    data: dict,
    device: torch.device,
) -> dict:
    """Train a SinkhornVAE with a given lam_max and evaluate."""

    N = data["n_features"]
    train_loader = data["train_loader"]
    test_loader = data["test_loader"]

    # ---- Build model ----
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = SinkhornVAE(
        N=N, d=D_EMBED, latent_dim=LATENT_DIM,
        num_sinkhorn_iters=10,
        decoder_activation="sigmoid",
        affinity_scale=AFFINITY_SCALE,
        base_channels=32,
    ).to(device)

    # Random init with scale=1.0
    with torch.no_grad():
        model.feature_embed.data.normal_(0, EMBED_INIT_SCALE)
        model.grid_embed.data.normal_(0, EMBED_INIT_SCALE)

    # ---- Optimizer: separate lr groups for arrangement vs VAE ----
    arrangement_params = [model.feature_embed, model.grid_embed]
    arr_ids = {id(p) for p in arrangement_params}
    vae_params = [p for p in model.parameters() if id(p) not in arr_ids]

    optimizer = torch.optim.Adam([
        {"params": arrangement_params, "lr": LR},
        {"params": vae_params, "lr": LR},
    ])

    # ---- Training loop ----
    tau = TAU_INIT
    mask = model.recon_mask

    for epoch in range(EPOCHS):
        model.train()

        # Beta warmup
        current_beta = BETA * min(1.0, (epoch + 1) / BETA_WARMUP)

        # Lambda schedule: tau-linear (ramp from 0 to lam_max as tau decreases)
        tau_range = TAU_INIT - TAU_MIN
        if tau_range > 0:
            current_lam = lam_max * (1.0 - (tau - TAU_MIN) / tau_range)
        else:
            current_lam = lam_max
        current_lam = max(0.0, min(lam_max, current_lam))

        epoch_recon = 0.0
        epoch_kl = 0.0
        epoch_perm = 0.0
        n_batches = 0

        for batch in train_loader:
            x = batch[0].to(device)
            I, I_hat, mu, log_var, P = model(x, tau=tau, use_gumbel=USE_GUMBEL)

            # Masked reconstruction loss
            recon_loss = ((I_hat - I) ** 2 * mask).sum(dim=(1, 2, 3)).mean()

            # KL with free bits
            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
            if FREE_BITS > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=FREE_BITS)
            kl_loss = kl_per_dim.sum(dim=1).mean()

            # Permutation entropy regularization
            perm_reg = -(P * torch.log(P + EPSILON)).sum() / P.shape[0]

            total_loss = recon_loss + current_beta * kl_loss + current_lam * perm_reg

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            epoch_recon += recon_loss.item()
            epoch_kl += kl_loss.item()
            epoch_perm += perm_reg.item()
            n_batches += 1

        # Temperature annealing
        tau = max(TAU_MIN, tau * TAU_DECAY)

        if (epoch + 1) % 20 == 0:
            print(
                f"  [lam={lam_max:.2f}] Epoch {epoch + 1}/{EPOCHS} | "
                f"tau={tau:.4f} | lam_eff={current_lam:.4f} | "
                f"recon={epoch_recon / n_batches:.4f} | "
                f"kl={epoch_kl / n_batches:.4f} | "
                f"perm={epoch_perm / n_batches:.4f}"
            )

    # ---- Evaluation ----
    model.eval()

    # 1. Harden permutation
    model.harden_permutation()
    perm = model.get_feature_order()

    # 2. Permutation quality
    with torch.no_grad():
        M = model.compute_affinity()
        P_soft = model.sinkhorn(M, tau=TAU_MIN, num_iters=50, use_gumbel=False)
        sparsity = P_soft.max(dim=1).values.mean().item()
        row_entropy = -(P_soft * torch.log(P_soft + EPSILON)).sum(dim=1).mean().item()

    # 3. Feature proximity
    X_train = data["train_loader"].dataset.tensors[0].numpy()
    H, W = choose_grid_size(N)
    proximity = compute_feature_proximity(X_train, perm, H, W, k=10)

    # 4a. I_soft MSE on test set
    n_valid = mask.sum().item()
    mse_soft_sum = 0.0
    kl_sum = 0.0
    n_test = 0

    with torch.no_grad():
        for batch in test_loader:
            x = batch[0].to(device)
            B = x.shape[0]
            I, I_hat, mu, log_var, P = model(x, tau=TAU_MIN, use_gumbel=False)
            mse_soft_sum += ((I_hat - I) ** 2 * mask).sum().item()
            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
            kl_sum += kl_per_dim.sum().item()
            n_test += B

    mse_soft = mse_soft_sum / (n_test * N)
    kl_test = kl_sum / n_test

    # 4b. I_hard MSE on test set (fair comparison)
    # Build I_hard from hardened permutation, then encode/decode
    P_hard = model.P_hard  # [N, N] one-hot
    mse_hard_sum = 0.0

    with torch.no_grad():
        for batch in test_loader:
            x = batch[0].to(device)
            B = x.shape[0]
            x_perm = x @ P_hard  # [B, N]
            if N < H * W:
                x_perm = F.pad(x_perm, (0, H * W - N))
            I_hard = x_perm.reshape(-1, 1, H, W)
            mu_h, log_var_h = model.encoder(I_hard)
            # Use mean (no sampling) for evaluation
            I_hat_h = model.decoder(mu_h)
            mse_hard_sum += ((I_hat_h - I_hard) ** 2 * mask).sum().item()

    mse_hard = mse_hard_sum / (n_test * N)

    # 5. Extract latent representations (using I_hard for fair comparison)
    all_mu = []
    with torch.no_grad():
        # Combined train + test
        for loader in [train_loader, test_loader]:
            for batch in loader:
                x = batch[0].to(device)
                x_perm = x @ P_hard
                if N < H * W:
                    x_perm = F.pad(x_perm, (0, H * W - N))
                I_hard_batch = x_perm.reshape(-1, 1, H, W)
                mu_h, _ = model.encoder(I_hard_batch)
                all_mu.append(mu_h.cpu().numpy())

    Z = np.concatenate(all_mu, axis=0)

    # Active dimensions: std > 0.01
    z_std = Z.std(axis=0)
    active_dims = int((z_std > 0.01).sum())

    # Labels: combined train + test
    labels = data["labels"]
    splits = data["splits"]
    combined_labels = np.concatenate([labels[splits["train"]], labels[splits["test"]]])

    # Encode labels to integers for clustering metrics
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_true = le.fit_transform(combined_labels)
    n_classes = len(le.classes_)

    # KMeans clustering
    km = KMeans(n_clusters=n_classes, random_state=SEED, n_init=10)
    y_pred = km.fit_predict(Z)

    sil = silhouette_score(Z, y_true) if len(set(y_true)) > 1 else 0.0
    ari = adjusted_rand_score(y_true, y_pred)
    ch = calinski_harabasz_score(Z, y_true) if len(set(y_true)) > 1 else 0.0

    metrics = {
        "lam_max": lam_max,
        "mse_soft": mse_soft,
        "mse_hard": mse_hard,
        "kl": kl_test,
        "active_dims": active_dims,
        "silhouette": sil,
        "ari": ari,
        "calinski_harabasz": ch,
        "sparsity": sparsity,
        "row_entropy": row_entropy,
        "proximity": proximity,
    }

    return metrics


def main() -> None:
    print("=" * 70)
    print("  Lambda Sweep: Permutation Entropy Regularization Weight")
    print("  Dataset: pbmc3k | Epochs: 200 | lam values:", LAM_VALUES)
    print("=" * 70)

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    data = load_pbmc3k(n_top_genes=2000, seed=SEED, batch_size=BATCH_SIZE)

    # Run sweep
    all_results = {}
    for lam_val in LAM_VALUES:
        print(f"\n{'=' * 60}")
        print(f"  Training with lam_max = {lam_val}")
        print(f"{'=' * 60}")

        t0 = time.time()
        metrics = train_one(lam_val, data, device)
        elapsed = time.time() - t0
        metrics["wall_time_sec"] = elapsed

        all_results[str(lam_val)] = metrics

        print(f"  lam={lam_val} done in {elapsed:.1f}s")
        print(f"    MSE_soft={metrics['mse_soft']:.6f} | "
              f"MSE_hard={metrics['mse_hard']:.6f} | "
              f"KL={metrics['kl']:.2f} | "
              f"Active={metrics['active_dims']} | "
              f"Sil={metrics['silhouette']:.4f} | "
              f"ARI={metrics['ari']:.4f} | "
              f"Sparsity={metrics['sparsity']:.4f}")

    # Save results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Convert any numpy types for JSON
    def _serializable(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    results_clean = {
        k: {kk: _serializable(vv) for kk, vv in v.items()}
        for k, v in all_results.items()
    }

    with open(str(OUTPUT_DIR / "results.json"), "w") as f:
        json.dump(results_clean, f, indent=2)

    # Print summary table
    print("\n" + "=" * 120)
    print("  SUMMARY: Lambda Sweep Results")
    print("=" * 120)
    header = (
        f"{'lam':>6} | {'MSE_soft':>10} | {'MSE_hard':>10} | "
        f"{'KL':>8} | {'Active':>6} | {'Sil':>7} | {'ARI':>7} | "
        f"{'CH':>10} | {'Sparsity':>8} | {'Proximity':>9}"
    )
    print(header)
    print("-" * 120)
    for lam_val in LAM_VALUES:
        m = all_results[str(lam_val)]
        print(
            f"{lam_val:>6.2f} | {m['mse_soft']:>10.6f} | {m['mse_hard']:>10.6f} | "
            f"{m['kl']:>8.2f} | {m['active_dims']:>6} | {m['silhouette']:>7.4f} | "
            f"{m['ari']:>7.4f} | {m['calinski_harabasz']:>10.1f} | "
            f"{m['sparsity']:>8.4f} | {m['proximity']:>9.4f}"
        )

    print(f"\nResults saved to {OUTPUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
