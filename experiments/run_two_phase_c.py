"""Smooth Annealing Approach C for SinkhornVAE.

Instead of a hard phase boundary, smoothly anneals the reconstruction target
from I_soft to I_hard over 200 epochs using an interpolation parameter alpha:

    target = (1 - alpha_t) * sg(I_soft) + alpha_t * sg(I_hard)

where sg() means stop_gradient (detach). Both I_soft and I_hard in the TARGET
are detached so gradients only flow through the encoder input path:
    I_soft -> Encoder -> z -> Decoder -> I_hat

Alpha schedule:
    - epochs 0-49:   alpha = 0.0  (pure soft target)
    - epochs 50-149: alpha linearly 0.0 -> 1.0
    - epochs 150+:   alpha = 1.0  (pure hard target)

Usage:
    python experiments/run_two_phase_c.py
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
    # ===================================================================
    # Hyperparameters
    # ===================================================================
    num_epochs = 200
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

    # Alpha annealing
    alpha_start = 0.0
    alpha_end = 1.0
    alpha_warmup = 50  # start annealing after epoch 50, reach 1.0 by epoch 150

    # ===================================================================
    # Setup
    # ===================================================================
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load data
    data = load_pbmc3k(n_top_genes=2000, seed=seed, batch_size=batch_size)
    train_loader = data["train_loader"]
    test_loader = data["test_loader"]
    N = data["n_features"]
    labels = data["labels"]
    splits = data["splits"]

    H, W = choose_grid_size(N)
    print(f"N={N}, grid={H}x{W}, pad={H * W - N}")

    # ===================================================================
    # Model
    # ===================================================================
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
    print(f"Embedding init: random normal scale={embed_init_scale}")

    # ===================================================================
    # Optimizer: separate lr groups
    # ===================================================================
    arrangement_params = [model.feature_embed, model.grid_embed]
    arrangement_param_ids = {id(p) for p in arrangement_params}
    vae_params = [p for p in model.parameters() if id(p) not in arrangement_param_ids]

    optimizer = torch.optim.Adam([
        {"params": arrangement_params, "lr": lr},
        {"params": vae_params, "lr": lr},
    ])
    print(f"Optimizer: arrangement lr={lr}, VAE lr={lr}")

    # ===================================================================
    # Training
    # ===================================================================
    mask = model.recon_mask  # [1, 1, H, W]
    tau = tau_init
    history = []
    t_start = time.time()

    print(f"\n{'=' * 60}")
    print(f"  Smooth Annealing Approach C")
    print(f"  {num_epochs} epochs, alpha warmup at epoch {alpha_warmup}")
    print(f"  alpha schedule: 0->0 (0-49), 0->1 (50-149), 1.0 (150+)")
    print(f"{'=' * 60}\n")

    for epoch in range(num_epochs):
        model.train()

        # --- Alpha schedule ---
        if epoch < alpha_warmup:
            alpha = alpha_start
        elif epoch < 150:
            alpha = alpha_start + (alpha_end - alpha_start) * (epoch - alpha_warmup) / 100.0
        else:
            alpha = alpha_end

        # --- Beta warmup ---
        if epoch < beta_warmup:
            current_beta = beta * (epoch + 1) / beta_warmup
        else:
            current_beta = beta

        # --- Lambda schedule (tau-linear) ---
        current_lam = lam * (1.0 - (tau - tau_min) / (tau_init - tau_min + 1e-12))
        current_lam = max(0.0, min(lam, current_lam))

        # --- Compute hard permutation once per epoch (expensive Hungarian) ---
        with torch.no_grad():
            perm_indices = model.get_feature_order()  # [N] numpy array

        epoch_recon = 0.0
        epoch_kl = 0.0
        epoch_perm_reg = 0.0
        epoch_total = 0.0
        n_batches = 0

        for batch in train_loader:
            x = batch[0].to(device)  # [B, N]

            # Forward: get I_soft (has gradients through P)
            I_soft, I_hat, mu, log_var, P = model(x, tau=tau, use_gumbel=use_gumbel)

            # Build I_hard (no gradient)
            with torch.no_grad():
                x_hard = x[:, perm_indices]  # [B, N]
                if N < H * W:
                    x_hard = F.pad(x_hard, (0, H * W - N))
                I_hard = x_hard.reshape(-1, 1, H, W)  # [B, 1, H, W]

            # Blended target: both detached so gradient only flows through encoder input
            target = (1.0 - alpha) * I_soft.detach() + alpha * I_hard

            # Reconstruction loss against blended target
            recon_loss = ((I_hat - target) ** 2 * mask).sum(dim=(1, 2, 3)).mean()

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
            epoch_perm_reg += perm_reg.item()
            epoch_total += total_loss.item()
            n_batches += 1

        # Temperature annealing
        tau = max(tau_min, tau * tau_decay)

        avg_recon = epoch_recon / n_batches
        avg_kl = epoch_kl / n_batches
        avg_perm_reg = epoch_perm_reg / n_batches
        avg_total = epoch_total / n_batches

        history.append({
            "epoch": epoch,
            "recon": avg_recon,
            "kl": avg_kl,
            "perm_reg": avg_perm_reg,
            "total": avg_total,
            "tau": tau,
            "alpha": alpha,
            "beta": current_beta,
            "lam": current_lam,
        })

        if (epoch + 1) % 10 == 0:
            elapsed = time.time() - t_start
            print(
                f"  Epoch {epoch + 1:3d}/{num_epochs} | "
                f"alpha={alpha:.3f} | tau={tau:.4f} | beta={current_beta:.2f} | lam={current_lam:.4f} | "
                f"recon={avg_recon:.4f} | kl={avg_kl:.4f} | perm={avg_perm_reg:.4f} | "
                f"total={avg_total:.4f} | {elapsed:.0f}s"
            )

    train_time = time.time() - t_start
    print(f"\nTraining complete in {train_time:.1f}s")

    # ===================================================================
    # Evaluation
    # ===================================================================
    print("\n--- Evaluation ---")

    # Harden permutation
    model.harden_permutation()
    perm_indices = model.get_feature_order()
    print(f"Permutation hardened. Feature order computed.")

    model.eval()

    # --- Per-feature MSE using I_hard ---
    mse_sum = 0.0
    n_test = 0
    mask_flat = mask.reshape(-1).bool()

    with torch.no_grad():
        for batch in test_loader:
            x = batch[0].to(device)
            B = x.shape[0]

            # Build I_hard
            x_hard = x[:, perm_indices]
            if N < H * W:
                x_hard = F.pad(x_hard, (0, H * W - N))
            I_hard = x_hard.reshape(-1, 1, H, W)

            # Encode I_hard -> z -> decode
            mu_eval, log_var_eval = model.encoder(I_hard)
            z = model.reparameterize(mu_eval, log_var_eval)
            I_hat = model.decoder(z)

            # MSE on valid pixels
            mse_sum += ((I_hat - I_hard) ** 2 * mask).sum().item()
            n_test += B

    per_feature_mse = mse_sum / (n_test * N)
    print(f"Test MSE (I_hard): {per_feature_mse:.6f}")

    # --- Final KL from last epoch ---
    final_kl = history[-1]["kl"]
    print(f"Final KL: {final_kl:.4f}")

    # --- Extract latent mu on combined train+test (using I_hard) ---
    all_mu = []

    with torch.no_grad():
        for loader in [train_loader, test_loader]:
            for batch in loader:
                x = batch[0].to(device)
                x_hard = x[:, perm_indices]
                if N < H * W:
                    x_hard = F.pad(x_hard, (0, H * W - N))
                I_hard = x_hard.reshape(-1, 1, H, W)
                mu_z, _ = model.encoder(I_hard)
                all_mu.append(mu_z.cpu().numpy())

    all_mu = np.concatenate(all_mu, axis=0)
    combined_labels = np.concatenate([labels[splits["train"]], labels[splits["test"]]])

    # --- Active dims: var(mu) > 0.01 ---
    mu_var = np.var(all_mu, axis=0)
    active_dims = int(np.sum(mu_var > 0.01))
    print(f"Active dims (var > 0.01): {active_dims}/{latent_dim}")

    # --- Silhouette, ARI, Calinski-Harabasz ---
    from sklearn.metrics import silhouette_score, adjusted_rand_score, calinski_harabasz_score
    from sklearn.cluster import KMeans

    n_clusters = 8
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    cluster_labels = kmeans.fit_predict(all_mu)

    # Encode string labels to integers for ARI
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    true_labels_int = le.fit_transform(combined_labels)

    silhouette = silhouette_score(all_mu, cluster_labels)
    ari = adjusted_rand_score(true_labels_int, cluster_labels)
    calinski = calinski_harabasz_score(all_mu, cluster_labels)

    print(f"Silhouette: {silhouette:.4f}")
    print(f"ARI (KMeans k={n_clusters}): {ari:.4f}")
    print(f"Calinski-Harabasz: {calinski:.2f}")

    # --- Feature proximity ---
    from experiments.run_experiment import compute_feature_proximity

    X_train = data["train_loader"].dataset.tensors[0].numpy()
    feature_prox = compute_feature_proximity(X_train, perm_indices, H, W, k=10)
    print(f"Feature proximity (k=10): {feature_prox:.4f}")

    # ===================================================================
    # Save results
    # ===================================================================
    output_dir = Path("results/two_phase_c")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "approach": "smooth_annealing_c",
        "dataset": "pbmc3k",
        "hyperparameters": {
            "num_epochs": num_epochs,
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
            "alpha_warmup": alpha_warmup,
        },
        "metrics": {
            "test_mse_hard": per_feature_mse,
            "final_kl": final_kl,
            "active_dims": active_dims,
            "silhouette": silhouette,
            "ari": ari,
            "calinski_harabasz": calinski,
            "feature_proximity": feature_prox,
        },
        "training_time_sec": train_time,
        "history": history,
    }

    results_path = output_dir / "results.json"
    with open(str(results_path), "w") as f:
        json.dump(results, f, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating,)) else o)
    print(f"\nResults saved to {results_path}")

    # Save model
    model_path = output_dir / "model.pt"
    torch.save(model.state_dict(), str(model_path))
    print(f"Model saved to {model_path}")

    # ===================================================================
    # Summary
    # ===================================================================
    print(f"\n{'=' * 60}")
    print(f"  Smooth Annealing Approach C — Results Summary")
    print(f"{'=' * 60}")
    print(f"  Test MSE (I_hard):      {per_feature_mse:.6f}")
    print(f"  Final KL:               {final_kl:.4f}")
    print(f"  Active dims:            {active_dims}/{latent_dim}")
    print(f"  Silhouette:             {silhouette:.4f}")
    print(f"  ARI (k={n_clusters}):            {ari:.4f}")
    print(f"  Calinski-Harabasz:      {calinski:.2f}")
    print(f"  Feature proximity:      {feature_prox:.4f}")
    print(f"  Training time:          {train_time:.1f}s")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
