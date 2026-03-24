#!/bin/bash
# Phase 3b: Control experiment
#
# Question: Is B5's MSE advantage from the ARRANGEMENT or from the
# TRAINING DYNAMICS (soft permutation acting as learnable mixing)?
#
# Control: Train FixedArrangementVAE using B5's hardened permutation.
# If Fixed(B5_perm) MSE ≈ B5 MSE → arrangement matters
# If Fixed(B5_perm) MSE ≈ B0 MSE → training dynamics matter

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

source /home/users/chensj16/s/venvs/dl2025/.venv/bin/activate

# We write a small Python script inline to avoid adding another experiment file.
python3 << 'PYEOF'
import sys, json, os, time
import numpy as np
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent if '__file__' in dir() else Path('.')))
sys.path.insert(0, '.')

from src.models.sinkhorn_vae import Encoder, Decoder, choose_grid_size, EPSILON
from src.data.loaders import load_pbmc3k
from experiments.run_experiment import (
    FixedArrangementVAE, train_fixed_vae, evaluate_fixed_vae,
    compute_feature_proximity,
)

# Load data
data = load_pbmc3k(n_top_genes=2000, test_size=0.15, val_size=0.15, seed=42)
X_train = data["X_train"]
N = data["n_features"]
grid_H, grid_W = choose_grid_size(N)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Build data loaders
train_ds = torch.utils.data.TensorDataset(torch.from_numpy(X_train).float())
test_ds = torch.utils.data.TensorDataset(torch.from_numpy(data["X_test"]).float())
train_loader = torch.utils.data.DataLoader(train_ds, batch_size=256, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=256, shuffle=False)

print(f"\nControl experiment: Fixed VAE with B5's learned permutation")
print(f"Dataset: pbmc3k, N={N}, grid={grid_H}x{grid_W}")
print(f"{'BC':>4} | {'Fixed(B5)':>12} | {'B5 orig':>10} | {'B0 orig':>10} | {'F(B5)/B0':>8}")
print("-" * 65)

for bc in [4, 8, 16, 32]:
    # Load B5's hardened permutation
    perm_path = f"results/phase3_capacity/bc{bc}/pbmc3k/B5/perm.npy"
    perm = np.load(perm_path)

    # Train FixedArrangementVAE with B5's permutation
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    model = FixedArrangementVAE(
        N=N, perm=perm, grid_H=grid_H, grid_W=grid_W,
        latent_dim=32, decoder_activation="sigmoid",
        base_channels=bc,
    ).to(device)

    t0 = time.time()
    history = train_fixed_vae(
        model, train_loader, device,
        num_epochs=200, lr=1e-3, beta=1.0,
    )
    elapsed = time.time() - t0

    metrics = evaluate_fixed_vae(model, test_loader, device)
    metrics["feature_proximity"] = compute_feature_proximity(
        X_train, perm, grid_H, grid_W, k=10
    )

    # Load original B5 and B0 results for comparison
    with open(f"results/phase3_capacity/bc{bc}/pbmc3k/B5/metrics.json") as f:
        b5_met = json.load(f)
    with open(f"results/phase3_capacity/bc{bc}/pbmc3k/B0/metrics.json") as f:
        b0_met = json.load(f)

    b5_mse = b5_met["mse"]
    b0_mse = b0_met.get("mse", b0_met.get("mse_mean"))
    fb5_mse = metrics["mse"]

    ratio = fb5_mse / b0_mse

    print(f"{bc:>4} | {fb5_mse:>12.6f} | {b5_mse:>10.6f} | {b0_mse:>10.6f} | {ratio:>8.4f}")

    # Save results
    outdir = Path(f"results/phase3_capacity/bc{bc}/pbmc3k/B5_fixed")
    outdir.mkdir(parents=True, exist_ok=True)
    with open(outdir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"      Feature proximity: {metrics['feature_proximity']:.2f} "
          f"(B5: {b5_met['feature_proximity']:.2f})")

print("\nIf Fixed(B5) ≈ B5 → arrangement matters")
print("If Fixed(B5) ≈ B0 → training dynamics matter, not arrangement")
PYEOF
