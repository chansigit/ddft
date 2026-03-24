"""Two-Phase Training Approach B for SinkhornVAE.

Phase 1 (100 epochs): Standard Sinkhorn training with I_soft target.
Phase 2 (100 epochs): Keep soft permutation as INPUT (gradients flow to P),
                      but use I_hard as reconstruction TARGET. P continues
                      to be optimized.

The key insight is that in Phase 2, the encoder still sees I_soft (so gradients
flow through P via the chain: dL/dP = dL/dI_hat * dI_hat/dz * dz/dmu * dmu/dI_soft * dI_soft/dP),
but the reconstruction target is I_hard (stop-gradient). This creates pressure
for P to converge toward a hard permutation that the decoder can faithfully
reconstruct.

Usage:
    python experiments/run_two_phase_b.py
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

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.sinkhorn_vae import SinkhornVAE, choose_grid_size, EPSILON
from src.data.loaders import load_pbmc3k


def main():
    # =====================================================================
    # Hyperparameters
    # =====================================================================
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

    # =====================================================================
    # Setup
    # =====================================================================
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    data = load_pbmc3k(n_top_genes=2000, seed=seed, batch_size=batch_size)
    N = data["n_features"]
    train_loader = data["train_loader"]
    test_loader = data["test_loader"]
    labels = data["labels"]
    splits = data["splits"]

    H, W = choose_grid_size(N)
    print(f"N={N}, grid={H}x{W}, pad={H * W - N}")

    # Build model
    model = SinkhornVAE(
        N=N,
        d=d,
        latent_dim=latent_dim,
        num_sinkhorn_iters=10,
        decoder_activation="sigmoid",
        normalize_embeddings=False,
        affinity_scale=affinity_scale,
        base_channels=32,
    ).to(device)

    # Random normal init for embeddings (scale=1.0)
    with torch.no_grad():
        model.feature_embed.data.normal_(0, embed_init_scale)
        model.grid_embed.data.normal_(0, embed_init_scale)
    print(f"Embedding init: random normal, scale={embed_init_scale}")

    # Separate parameter groups
    arrangement_params = [model.feature_embed, model.grid_embed]
    arrangement_param_ids = {id(p) for p in arrangement_params}
    vae_params = [p for p in model.parameters() if id(p) not in arrangement_param_ids]

    optimizer = torch.optim.Adam([
        {"params": arrangement_params, "lr": lr},
        {"params": vae_params, "lr": lr},
    ])

    mask = model.recon_mask  # [1, 1, H, W]

    # =====================================================================
    # Phase 1: Standard Sinkhorn training with I_soft target
    # =====================================================================
    print("\n" + "=" * 70)
    print("  PHASE 1: Standard Sinkhorn training (I_soft target)")
    print("=" * 70)

    tau = tau_init
    history_phase1 = []
    t0 = time.time()

    for epoch in range(epochs_phase1):
        model.train()
        epoch_recon = 0.0
        epoch_kl = 0.0
        epoch_perm = 0.0
        epoch_total = 0.0
        n_batches = 0

        # Beta warmup
        if epoch < beta_warmup:
            current_beta = beta * (epoch + 1) / beta_warmup
        else:
            current_beta = beta

        # Lambda schedule (same as standard: ramp up as tau decreases)
        current_lam = lam * (1.0 - (tau - tau_min) / (tau_init - tau_min + 1e-12))
        current_lam = max(0.0, min(lam, current_lam))

        for batch in train_loader:
            x = batch[0].to(device)

            I_soft, I_hat, mu, log_var, P = model(x, tau=tau, use_gumbel=use_gumbel)

            # Reconstruction loss
            recon_loss = ((I_hat - I_soft) ** 2 * mask).sum(dim=(1, 2, 3)).mean()

            # KL with free bits
            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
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

            epoch_recon += recon_loss.item()
            epoch_kl += kl_loss.item()
            epoch_perm += perm_reg.item()
            epoch_total += total_loss.item()
            n_batches += 1

        # Tau annealing
        tau = max(tau_min, tau * tau_decay)

        avg = {
            "total": epoch_total / n_batches,
            "recon": epoch_recon / n_batches,
            "kl": epoch_kl / n_batches,
            "perm_reg": epoch_perm / n_batches,
        }
        history_phase1.append(avg)

        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                P_eval = model.sinkhorn(
                    model.compute_affinity(), tau=tau,
                    num_iters=model.num_sinkhorn_iters,
                )
                sparsity = P_eval.max(dim=1).values.mean().item()
            print(
                f"  [P1] Epoch {epoch + 1}/{epochs_phase1} | "
                f"tau={tau:.4f} | beta={current_beta:.3f} | lam={current_lam:.4f} | "
                f"recon={avg['recon']:.4f} | kl={avg['kl']:.4f} | "
                f"perm={avg['perm_reg']:.4f} | sparsity={sparsity:.4f}"
            )

    phase1_time = time.time() - t0
    print(f"\n  Phase 1 complete in {phase1_time:.1f}s. Final tau={tau:.4f}")

    # =====================================================================
    # Phase 2: I_soft input, I_hard target
    # =====================================================================
    print("\n" + "=" * 70)
    print("  PHASE 2: I_soft input, I_hard reconstruction target")
    print("=" * 70)

    # Reset optimizer for Phase 2 (fresh momentum)
    optimizer_p2 = torch.optim.Adam([
        {"params": arrangement_params, "lr": lr},
        {"params": vae_params, "lr": lr},
    ])

    history_phase2 = []
    t0 = time.time()

    for epoch in range(epochs_phase2):
        model.train()
        epoch_recon = 0.0
        epoch_kl = 0.0
        epoch_perm = 0.0
        epoch_total = 0.0
        n_batches = 0

        # Continue tau decay from where Phase 1 ended (if not at min)
        # tau is already carried over from Phase 1

        for batch in train_loader:
            x = batch[0].to(device)

            # Forward pass: encoder sees I_soft (gradients flow to P)
            I_soft, I_hat, mu, log_var, P = model(x, tau=tau, use_gumbel=False)

            # Build I_hard (detached, no gradient)
            with torch.no_grad():
                perm_indices = model.get_feature_order()  # recompute each batch
                x_hard = x[:, perm_indices]
                if N < H * W:
                    x_hard_padded = F.pad(x_hard, (0, H * W - N))
                else:
                    x_hard_padded = x_hard
                I_hard = x_hard_padded.reshape(-1, 1, H, W)

            # Loss: compare I_hat with I_hard (NOT I_soft)
            recon_loss = ((I_hat - I_hard) ** 2 * mask).sum(dim=(1, 2, 3)).mean()

            # KL with free bits
            kl_per_dim = -0.5 * (1 + log_var - mu.pow(2) - log_var.exp())
            if free_bits > 0:
                kl_per_dim = torch.clamp(kl_per_dim, min=free_bits)
            kl_loss = kl_per_dim.sum(dim=1).mean()

            # Still use perm_reg to push P toward hard
            perm_reg = -(P * torch.log(P + EPSILON)).sum() / P.shape[0]

            # Beta=1.0 (no warmup in Phase 2), lam=0.05 constant
            total_loss = recon_loss + beta * kl_loss + lam * perm_reg

            optimizer_p2.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer_p2.step()

            epoch_recon += recon_loss.item()
            epoch_kl += kl_loss.item()
            epoch_perm += perm_reg.item()
            epoch_total += total_loss.item()
            n_batches += 1

        # Continue tau decay
        tau = max(tau_min, tau * tau_decay)

        avg = {
            "total": epoch_total / n_batches,
            "recon": epoch_recon / n_batches,
            "kl": epoch_kl / n_batches,
            "perm_reg": epoch_perm / n_batches,
        }
        history_phase2.append(avg)

        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                P_eval = model.sinkhorn(
                    model.compute_affinity(), tau=tau,
                    num_iters=model.num_sinkhorn_iters,
                )
                sparsity = P_eval.max(dim=1).values.mean().item()
            print(
                f"  [P2] Epoch {epoch + 1}/{epochs_phase2} | "
                f"tau={tau:.4f} | "
                f"recon={avg['recon']:.4f} | kl={avg['kl']:.4f} | "
                f"perm={avg['perm_reg']:.4f} | sparsity={sparsity:.4f}"
            )

    phase2_time = time.time() - t0
    print(f"\n  Phase 2 complete in {phase2_time:.1f}s. Final tau={tau:.4f}")

    # =====================================================================
    # Evaluation
    # =====================================================================
    print("\n" + "=" * 70)
    print("  EVALUATION")
    print("=" * 70)

    # Harden permutation
    model.harden_permutation()
    perm_indices = model.get_feature_order()
    print(f"  Hardened permutation obtained ({len(perm_indices)} features)")

    model.eval()

    # ---- Per-feature MSE on test set using I_hard as input ----
    mse_sum = 0.0
    n_test = 0
    last_kl = history_phase2[-1]["kl"]

    # Also collect latents for clustering metrics
    all_mu_list = []

    with torch.no_grad():
        for batch in test_loader:
            x = batch[0].to(device)
            B = x.shape[0]

            # Build I_hard from hardened permutation
            x_hard = x[:, perm_indices]
            if N < H * W:
                x_hard_padded = F.pad(x_hard, (0, H * W - N))
            else:
                x_hard_padded = x_hard
            I_hard = x_hard_padded.reshape(-1, 1, H, W)

            # Encode I_hard, decode, compare
            mu, log_var = model.encoder(I_hard)
            z = model.reparameterize(mu, log_var)
            I_hat = model.decoder(z)

            # MSE on valid pixels
            mse_sum += ((I_hat - I_hard) ** 2 * mask).sum().item()
            n_test += B

            all_mu_list.append(mu.cpu())

    test_mse = mse_sum / (n_test * N)
    print(f"  Test MSE (per-feature, I_hard): {test_mse:.6f}")
    print(f"  Final KL (last epoch): {last_kl:.4f}")

    # ---- Extract latents on combined train+test data (using I_hard) ----
    all_mu_combined = []

    with torch.no_grad():
        for loader in [train_loader, test_loader]:
            for batch in loader:
                x = batch[0].to(device)
                x_hard = x[:, perm_indices]
                if N < H * W:
                    x_hard_padded = F.pad(x_hard, (0, H * W - N))
                else:
                    x_hard_padded = x_hard
                I_hard = x_hard_padded.reshape(-1, 1, H, W)
                mu, _ = model.encoder(I_hard)
                all_mu_combined.append(mu.cpu())

    latents = torch.cat(all_mu_combined, dim=0).numpy()
    print(f"  Latent shape: {latents.shape}")

    # Active dims
    latent_var = np.var(latents, axis=0)
    active_dims = int((latent_var > 0.01).sum())
    print(f"  Active dims (var > 0.01): {active_dims}/{latent_dim}")

    # Labels for clustering
    combined_labels = np.concatenate([labels[splits["train"]], labels[splits["test"]]])
    print(f"  Combined labels shape: {combined_labels.shape}")

    # Clustering metrics
    from sklearn.metrics import silhouette_score, calinski_harabasz_score, adjusted_rand_score
    from sklearn.cluster import KMeans

    n_clusters = 8
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    cluster_labels = kmeans.fit_predict(latents)

    # Encode string labels to integers for ARI
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    true_labels_int = le.fit_transform(combined_labels)

    silhouette = silhouette_score(latents, true_labels_int)
    ari = adjusted_rand_score(true_labels_int, cluster_labels)
    calinski = calinski_harabasz_score(latents, true_labels_int)

    print(f"  Silhouette: {silhouette:.4f}")
    print(f"  ARI (KMeans k={n_clusters}): {ari:.4f}")
    print(f"  Calinski-Harabasz: {calinski:.2f}")

    # Feature proximity
    from experiments.run_experiment import compute_feature_proximity
    X_train = train_loader.dataset.tensors[0].numpy()
    proximity = compute_feature_proximity(X_train, perm_indices, H, W, k=10)
    print(f"  Feature proximity (k=10): {proximity:.4f}")

    # =====================================================================
    # Save results
    # =====================================================================
    output_dir = Path("results/two_phase_b")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "method": "two_phase_b",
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
            "use_gumbel_phase1": use_gumbel,
            "affinity_scale": affinity_scale,
            "embed_init_scale": embed_init_scale,
        },
        "metrics": {
            "test_mse_per_feature": test_mse,
            "final_kl": last_kl,
            "active_dims": active_dims,
            "silhouette": silhouette,
            "ari": ari,
            "calinski_harabasz": calinski,
            "feature_proximity_k10": proximity,
        },
        "training": {
            "phase1_time_sec": phase1_time,
            "phase2_time_sec": phase2_time,
            "total_time_sec": phase1_time + phase2_time,
            "final_tau": tau,
        },
        "history_phase1": history_phase1,
        "history_phase2": history_phase2,
    }

    # Save results JSON
    results_path = output_dir / "results.json"
    with open(str(results_path), "w") as f:
        json.dump(results, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating,)) else o)
    print(f"\n  Results saved to {results_path}")

    # Save model
    model_path = output_dir / "model.pt"
    torch.save(model.state_dict(), str(model_path))
    print(f"  Model saved to {model_path}")

    # =====================================================================
    # Summary
    # =====================================================================
    print("\n" + "=" * 70)
    print("  TWO-PHASE B TRAINING SUMMARY")
    print("=" * 70)
    print(f"  Test MSE (per-feature):   {test_mse:.6f}")
    print(f"  Final KL:                 {last_kl:.4f}")
    print(f"  Active dims:              {active_dims}/{latent_dim}")
    print(f"  Silhouette:               {silhouette:.4f}")
    print(f"  ARI:                      {ari:.4f}")
    print(f"  Calinski-Harabasz:        {calinski:.2f}")
    print(f"  Feature proximity (k=10): {proximity:.4f}")
    print(f"  Phase 1 time:             {phase1_time:.1f}s")
    print(f"  Phase 2 time:             {phase2_time:.1f}s")
    print(f"  Total time:               {phase1_time + phase2_time:.1f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
