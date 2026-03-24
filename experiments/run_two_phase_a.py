"""Two-Phase Training Approach A for SinkhornVAE.

Phase 1 (100 epochs): Standard Sinkhorn training with I_soft target.
Phase 2 (100 epochs): Harden P via Hungarian algorithm, freeze arrangement
    embeddings (feature_embed, grid_embed), and finetune encoder/decoder
    with I_hard as both input and target.

Usage:
    python experiments/run_two_phase_a.py
"""

import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
_EXP_DIR = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

from src.models.sinkhorn_vae import SinkhornVAE, choose_grid_size, EPSILON
from src.data.loaders import load_pbmc3k
from run_experiment import compute_feature_proximity, _get_train_data_numpy


# ===================================================================
# Main
# ===================================================================

def main() -> None:
    # ------------------------------------------------------------------
    # Hyperparameters
    # ------------------------------------------------------------------
    epochs_phase1 = 100
    epochs_phase2 = 100
    lr = 1e-3
    beta = 1.0
    beta_warmup = 50
    free_bits = 0.25
    latent_dim = 32
    batch_size = 256
    seed = 42

    # Sinkhorn
    d = 64
    tau_init = 1.0
    tau_min = 0.1
    tau_decay = 0.98
    lam = 0.05
    use_gumbel = True
    affinity_scale = 1.0

    # Embedding init
    embed_init_scale = 1.0

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    print("\nLoading pbmc3k ...")
    data = load_pbmc3k(n_top_genes=2000, seed=seed, batch_size=batch_size)
    N = data["n_features"]
    H, W = choose_grid_size(N)
    train_loader = data["train_loader"]
    test_loader = data["test_loader"]
    splits = data["splits"]
    labels = data["labels"]
    X_train = _get_train_data_numpy(data)

    print(f"N={N}, grid={H}x{W}, pad={H*W - N}")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = SinkhornVAE(
        N=N, d=d, latent_dim=latent_dim,
        num_sinkhorn_iters=10,
        decoder_activation="sigmoid",
        affinity_scale=affinity_scale,
        base_channels=32,
    ).to(device)

    # Random normal init with scale=1.0
    with torch.no_grad():
        model.feature_embed.data.normal_(0, embed_init_scale)
        model.grid_embed.data.normal_(0, embed_init_scale)
    print(f"Embedding init: random normal (scale={embed_init_scale})")

    mask = model.recon_mask  # [1, 1, H, W]

    # ------------------------------------------------------------------
    # Phase 1: I_soft training (100 epochs)
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  PHASE 1: I_soft Sinkhorn training ({} epochs)".format(epochs_phase1))
    print("=" * 70)

    # Separate lr groups
    arrangement_params = [model.feature_embed, model.grid_embed]
    arr_ids = {id(p) for p in arrangement_params}
    vae_params = [p for p in model.parameters() if id(p) not in arr_ids]

    optimizer_p1 = torch.optim.Adam([
        {"params": arrangement_params, "lr": lr},
        {"params": vae_params, "lr": lr},
    ])

    tau = tau_init
    history_p1 = []
    t0_p1 = time.time()

    for epoch in range(epochs_phase1):
        model.train()
        epoch_losses = {}

        # Beta warmup: linear 0 -> beta over beta_warmup epochs
        if epoch < beta_warmup:
            current_beta = beta * (epoch / beta_warmup)
        else:
            current_beta = beta

        for batch in train_loader:
            x = batch[0].to(device)

            I, I_hat, mu, log_var, P = model(x, tau=tau, use_gumbel=use_gumbel)

            # Corrected recon: sum over features per sample, mean over batch
            recon_loss = ((I_hat - I) ** 2 * mask).sum(dim=(1, 2, 3)).mean()

            # KL with free bits
            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl_loss = kl_per_dim.sum(dim=1).mean()

            # Perm entropy
            perm_reg = -(P * torch.log(P + EPSILON)).sum() / P.shape[0]

            # Lambda schedule: tau-linear
            current_lam = lam * (1.0 - (tau - tau_min) / (tau_init - tau_min + 1e-12))
            current_lam = max(0.0, min(lam, current_lam))

            total_loss = recon_loss + current_beta * kl_loss + current_lam * perm_reg

            optimizer_p1.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer_p1.step()

            loss_dict = {
                "total": total_loss.item(),
                "recon": recon_loss.item(),
                "kl": kl_loss.item(),
                "perm_reg": perm_reg.item(),
            }
            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v

        # Tau annealing
        tau = max(tau_min, tau * tau_decay)

        n_batches = len(train_loader)
        avg = {k: v / n_batches for k, v in epoch_losses.items()}
        history_p1.append(avg)

        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                P_eval = model.sinkhorn(
                    model.compute_affinity(), tau=tau,
                    num_iters=model.num_sinkhorn_iters,
                )
                sparsity = P_eval.max(dim=1).values.mean().item()
            print(
                f"  [P1] Epoch {epoch+1}/{epochs_phase1} | "
                f"tau={tau:.4f} | lam={current_lam:.4f} | beta={current_beta:.4f} | "
                f"recon={avg['recon']:.6f} | kl={avg['kl']:.4f} | "
                f"perm_reg={avg['perm_reg']:.4f} | sparsity={sparsity:.4f}"
            )

    p1_time = time.time() - t0_p1
    print(f"\n  Phase 1 complete in {p1_time:.1f}s")
    print(f"  Final Phase 1: recon={avg['recon']:.6f}, kl={avg['kl']:.4f}")

    # ------------------------------------------------------------------
    # Transition: Harden permutation + freeze embeddings
    # ------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("  Hardening permutation (Hungarian algorithm) ...")
    row_ind, col_ind = model.harden_permutation()
    perm_indices = model.get_feature_order()  # [N] array
    print(f"  Permutation hardened. P_hard registered as buffer.")

    # Freeze embeddings
    model.feature_embed.requires_grad_(False)
    model.grid_embed.requires_grad_(False)
    print("  Embeddings frozen (feature_embed, grid_embed).")

    # ------------------------------------------------------------------
    # Phase 2: I_hard finetune (100 epochs)
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  PHASE 2: I_hard finetune ({} epochs)".format(epochs_phase2))
    print("=" * 70)

    # New optimizer with only encoder/decoder params (exclude frozen embeddings)
    p2_params = [p for p in model.parameters() if p.requires_grad]
    optimizer_p2 = torch.optim.Adam(p2_params, lr=lr)
    print(f"  Phase 2 optimizer: {sum(p.numel() for p in p2_params)} trainable params")

    # Precompute hard permutation index tensor
    perm_indices_t = torch.from_numpy(perm_indices).long().to(device)

    history_p2 = []
    t0_p2 = time.time()

    for epoch in range(epochs_phase2):
        model.train()
        epoch_losses = {}

        for batch in train_loader:
            x = batch[0].to(device)
            B = x.shape[0]

            # Build I_hard: apply hard permutation to x
            x_hard = x[:, perm_indices_t]  # [B, N]
            if N < H * W:
                x_hard = F.pad(x_hard, (0, H * W - N))
            I_hard = x_hard.reshape(-1, 1, H, W)

            # Encode/decode I_hard directly (bypass soft permutation)
            mu, log_var = model.encoder(I_hard)
            std = torch.exp(0.5 * log_var)
            z = mu + std * torch.randn_like(std)
            I_hat = model.decoder(z)

            # Loss: corrected recon + KL with free bits (no perm_reg)
            recon_loss = ((I_hat - I_hard) ** 2 * mask).sum(dim=(1, 2, 3)).mean()

            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl_loss = kl_per_dim.sum(dim=1).mean()

            total_loss = recon_loss + beta * kl_loss

            optimizer_p2.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer_p2.step()

            loss_dict = {
                "total": total_loss.item(),
                "recon": recon_loss.item(),
                "kl": kl_loss.item(),
            }
            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0.0) + v

        n_batches = len(train_loader)
        avg = {k: v / n_batches for k, v in epoch_losses.items()}
        history_p2.append(avg)

        if (epoch + 1) % 10 == 0:
            print(
                f"  [P2] Epoch {epoch+1}/{epochs_phase2} | "
                f"recon={avg['recon']:.6f} | kl={avg['kl']:.4f}"
            )

    p2_time = time.time() - t0_p2
    print(f"\n  Phase 2 complete in {p2_time:.1f}s")
    print(f"  Final Phase 2: recon={avg['recon']:.6f}, kl={avg['kl']:.4f}")

    # ------------------------------------------------------------------
    # Evaluation on test set using I_hard
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  EVALUATION (test set, I_hard input/target)")
    print("=" * 70)

    model.eval()
    n_valid = mask.sum().item()
    mse_sum = 0.0
    kl_sum = 0.0
    n_test = 0

    all_mu_test = []

    with torch.no_grad():
        for batch in test_loader:
            x = batch[0].to(device)
            B = x.shape[0]

            x_hard = x[:, perm_indices_t]
            if N < H * W:
                x_hard = F.pad(x_hard, (0, H * W - N))
            I_hard = x_hard.reshape(-1, 1, H, W)

            mu, log_var = model.encoder(I_hard)
            std = torch.exp(0.5 * log_var)
            z = mu + std * torch.randn_like(std)
            I_hat = model.decoder(z)

            mse_sum += ((I_hat - I_hard) ** 2 * mask).sum().item()
            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
            kl_sum += kl_per_dim.sum().item()
            n_test += B
            all_mu_test.append(mu.cpu())

    test_mse = mse_sum / (n_test * N)
    test_kl = kl_sum / n_test  # per-sample total KL

    print(f"  Test MSE (per-feature): {test_mse:.6f}")
    print(f"  Test KL: {test_kl:.4f}")

    # Final KL from last epoch (training)
    final_train_kl = history_p2[-1]["kl"]

    # ------------------------------------------------------------------
    # Latent analysis: extract mu on combined train+test using I_hard
    # ------------------------------------------------------------------
    print("\n  Extracting latent representations ...")
    model.eval()
    all_mu = []

    with torch.no_grad():
        # Train data
        for batch in train_loader:
            x = batch[0].to(device)
            x_hard = x[:, perm_indices_t]
            if N < H * W:
                x_hard = F.pad(x_hard, (0, H * W - N))
            I_hard = x_hard.reshape(-1, 1, H, W)
            mu, _ = model.encoder(I_hard)
            all_mu.append(mu.cpu())

        # Test data
        for batch in test_loader:
            x = batch[0].to(device)
            x_hard = x[:, perm_indices_t]
            if N < H * W:
                x_hard = F.pad(x_hard, (0, H * W - N))
            I_hard = x_hard.reshape(-1, 1, H, W)
            mu, _ = model.encoder(I_hard)
            all_mu.append(mu.cpu())

    all_mu_np = torch.cat(all_mu, dim=0).numpy()  # [n_train + n_test, latent_dim]
    combined_labels = np.concatenate([labels[splits["train"]], labels[splits["test"]]])

    # Active dims
    mu_var = np.var(all_mu_np, axis=0)
    active_dims = int((mu_var > 0.01).sum())
    print(f"  Active dims (var > 0.01): {active_dims}/{latent_dim}")

    # Latent quality metrics using sklearn
    from sklearn.metrics import silhouette_score, calinski_harabasz_score
    from sklearn.cluster import KMeans

    n_clusters = 8

    # Silhouette score (on true labels)
    sil_score = silhouette_score(all_mu_np, combined_labels)
    print(f"  Silhouette (true labels): {sil_score:.4f}")

    # KMeans -> ARI
    from sklearn.metrics import adjusted_rand_score
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    km_labels = kmeans.fit_predict(all_mu_np)
    ari = adjusted_rand_score(combined_labels, km_labels)
    print(f"  ARI (KMeans k={n_clusters}): {ari:.4f}")

    # Calinski-Harabasz (on true labels)
    ch_score = calinski_harabasz_score(all_mu_np, combined_labels)
    print(f"  Calinski-Harabasz: {ch_score:.2f}")

    # Feature proximity
    proximity = compute_feature_proximity(X_train, perm_indices, H, W, k=10)
    print(f"  Feature proximity (k=10): {proximity:.2f}")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    outdir = Path("results/two_phase_a")
    outdir.mkdir(parents=True, exist_ok=True)

    results = {
        "dataset": "pbmc3k",
        "hyperparameters": {
            "epochs_phase1": epochs_phase1,
            "epochs_phase2": epochs_phase2,
            "lr": lr,
            "beta": beta,
            "beta_warmup": beta_warmup,
            "free_bits": free_bits,
            "latent_dim": latent_dim,
            "batch_size": batch_size,
            "seed": seed,
            "d": d,
            "tau_init": tau_init,
            "tau_min": tau_min,
            "tau_decay": tau_decay,
            "lam": lam,
            "use_gumbel": use_gumbel,
            "affinity_scale": affinity_scale,
            "embed_init_scale": embed_init_scale,
        },
        "phase1": {
            "epochs": epochs_phase1,
            "wall_time_sec": p1_time,
            "final_recon": history_p1[-1]["recon"],
            "final_kl": history_p1[-1]["kl"],
            "final_perm_reg": history_p1[-1]["perm_reg"],
            "history": history_p1,
        },
        "phase2": {
            "epochs": epochs_phase2,
            "wall_time_sec": p2_time,
            "final_recon": history_p2[-1]["recon"],
            "final_kl": history_p2[-1]["kl"],
            "history": history_p2,
        },
        "evaluation": {
            "test_mse_per_feature": test_mse,
            "test_kl": test_kl,
            "active_dims": active_dims,
            "latent_dim": latent_dim,
            "silhouette": sil_score,
            "ari": ari,
            "calinski_harabasz": ch_score,
            "feature_proximity": proximity,
        },
        "total_wall_time_sec": p1_time + p2_time,
    }

    # Save results.json
    with open(str(outdir / "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Save model
    torch.save(model.state_dict(), str(outdir / "model.pt"))

    # ------------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("  SUMMARY: Two-Phase Training Approach A")
    print("=" * 70)
    print(f"  {'Metric':<30} {'Value':>15}")
    print(f"  {'-'*30} {'-'*15}")
    print(f"  {'Dataset':<30} {'pbmc3k':>15}")
    print(f"  {'Phase 1 epochs':<30} {epochs_phase1:>15}")
    print(f"  {'Phase 2 epochs':<30} {epochs_phase2:>15}")
    print(f"  {'Phase 1 time (s)':<30} {p1_time:>15.1f}")
    print(f"  {'Phase 2 time (s)':<30} {p2_time:>15.1f}")
    print(f"  {'Total time (s)':<30} {p1_time + p2_time:>15.1f}")
    print(f"  {'':<30} {''}")
    print(f"  {'--- Phase 1 final ---':<30} {''}")
    print(f"  {'  Recon loss':<30} {history_p1[-1]['recon']:>15.6f}")
    print(f"  {'  KL loss':<30} {history_p1[-1]['kl']:>15.4f}")
    print(f"  {'  Perm reg':<30} {history_p1[-1]['perm_reg']:>15.4f}")
    print(f"  {'':<30} {''}")
    print(f"  {'--- Phase 2 final ---':<30} {''}")
    print(f"  {'  Recon loss':<30} {history_p2[-1]['recon']:>15.6f}")
    print(f"  {'  KL loss':<30} {history_p2[-1]['kl']:>15.4f}")
    print(f"  {'':<30} {''}")
    print(f"  {'--- Test evaluation ---':<30} {''}")
    print(f"  {'  MSE (per-feature)':<30} {test_mse:>15.6f}")
    print(f"  {'  KL':<30} {test_kl:>15.4f}")
    print(f"  {'  Active dims':<30} {str(active_dims) + '/' + str(latent_dim):>15}")
    print(f"  {'  Silhouette':<30} {sil_score:>15.4f}")
    print(f"  {'  ARI (KMeans k=8)':<30} {ari:>15.4f}")
    print(f"  {'  Calinski-Harabasz':<30} {ch_score:>15.2f}")
    print(f"  {'  Feature proximity (k=10)':<30} {proximity:>15.2f}")
    print("=" * 70)
    print(f"\n  Results saved to {outdir}/results.json")
    print(f"  Model saved to {outdir}/model.pt")


if __name__ == "__main__":
    main()
