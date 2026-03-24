"""Experiment: STE Classification + Latent Quality Evaluation.

Tests classification with STE-hardened input (P_hard in forward, P_soft
gradient in backward) and evaluates latent representation quality.

Key insight: classification has an EXTERNAL target (class labels), unlike
reconstruction where input=target makes all permutations equivalent.
With STE, the encoder sees crisp images (one feature per pixel) from epoch 0,
so the classification gradient provides informative signal about arrangement.

Additionally evaluates latent z quality via clustering metrics (silhouette,
ARI), addressing that a VAE's purpose is good latent representations, not
just reconstruction MSE.

Conditions:
  B0:      Random arrangement + classifier
  B5_soft: Original Sinkhorn (soft P input) + classifier
  B5_ste:  STE hardened input + classifier (NEW)

Usage:
    python experiments/run_ste_classification.py --dataset pbmc3k --epochs 200
    python experiments/run_ste_classification.py --dataset mini-tms --epochs 200
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
_EXP_DIR = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)

from src.models.sinkhorn_vae import Encoder, choose_grid_size, EPSILON
from src.data.loaders import load_pbmc3k, load_mini_tms
from run_experiment import random_arrangement, umap_arrangement, _get_train_data_numpy
from run_classification import (
    FixedArrangementClassifier,
    SinkhornClassifier,
    make_labeled_loaders,
    train_fixed_classifier,
    train_sinkhorn_classifier,
    evaluate_classifier,
    compute_feature_proximity,
)


# ===================================================================
# STE Classifier: P_hard in forward, P_soft gradients in backward
# ===================================================================


class STEClassifier(nn.Module):
    """Conv classifier with STE-hardened input.

    Forward path: x -> P_hard^T @ x -> Reshape -> Encoder -> z -> Classifier
    Backward path: gradients flow through P_soft via STE trick:
        P_ste = P_hard + P_soft - sg(P_soft)
        Forward value = P_hard (crisp image, one gene per pixel)
        Backward gradient = d/dtheta P_soft (through Sinkhorn)

    P_hard is computed via Hungarian algorithm on M, updated once per epoch.
    The encoder always sees real feature values (no blurry mixing), so
    classification gradients provide cleaner signal about arrangement quality.
    """

    def __init__(
        self,
        N: int,
        n_classes: int,
        d: int = 64,
        latent_dim: int = 32,
        num_sinkhorn_iters: int = 10,
        affinity_scale: float = 1.0,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        self.N = N
        self.d = d
        self.num_sinkhorn_iters = num_sinkhorn_iters
        self.affinity_scale = affinity_scale
        self.H, self.W = choose_grid_size(N)

        # Learnable arrangement embeddings
        self.feature_embed = nn.Parameter(torch.randn(N, d) * 1.0)
        self.grid_embed = nn.Parameter(torch.randn(N, d) * 1.0)

        # Encoder + classifier
        self.encoder = Encoder(self.H, self.W, latent_dim, base_channels)
        self.classifier = nn.Linear(latent_dim, n_classes)

        # P_hard (updated per epoch, not a parameter)
        self.P_hard: Optional[torch.Tensor] = None

        n_params = sum(p.numel() for p in self.parameters())
        print(f"STEClassifier: N={N}, classes={n_classes}, "
              f"grid={self.H}x{self.W}, d={d}, base_ch={base_channels}, "
              f"params={n_params:,}")

    def compute_affinity(self) -> torch.Tensor:
        return self.feature_embed @ self.grid_embed.T * self.affinity_scale

    def sinkhorn(self, M: torch.Tensor, tau: float, use_gumbel: bool = False) -> torch.Tensor:
        """Log-domain Sinkhorn. Returns P [N, N] (NOT log P)."""
        log_alpha = M / tau
        if use_gumbel and self.training:
            G = -torch.log(-torch.log(torch.rand_like(log_alpha).clamp(EPSILON, 1.0)))
            log_alpha = log_alpha + G

        for _ in range(self.num_sinkhorn_iters):
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=0, keepdim=True)

        return torch.exp(log_alpha)

    def update_p_hard(self) -> None:
        """Recompute P_hard from current M via Hungarian algorithm."""
        with torch.no_grad():
            M = self.compute_affinity()
            cost = -M.cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost)
            P_hard = torch.zeros(self.N, self.N, device=self.feature_embed.device)
            P_hard[row_ind, col_ind] = 1.0
            self.P_hard = P_hard

    def forward(
        self, x: torch.Tensor, tau: float = 1.0, use_gumbel: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with STE-hardened input.

        Returns: (logits [B, C], P_soft [N, N])
        """
        M = self.compute_affinity()
        P_soft = self.sinkhorn(M, tau, use_gumbel)

        # STE trick:
        # Forward: P_ste = P_hard (crisp, one feature per pixel)
        # Backward: dP_ste/dtheta = dP_soft/dtheta
        if self.P_hard is not None:
            P_ste = self.P_hard + P_soft - P_soft.detach()
        else:
            P_ste = P_soft  # fallback before first update

        # Apply arrangement: x_arr = x @ P_ste  [B, N]
        x_arr = x @ P_ste

        # Pad + reshape to image
        if self.N < self.H * self.W:
            x_arr = F_torch.pad(x_arr, (0, self.H * self.W - self.N))
        I = x_arr.reshape(-1, 1, self.H, self.W)

        # Encode + classify
        mu, _ = self.encoder(I)
        logits = self.classifier(mu)

        return logits, P_soft

    def harden_permutation(self) -> np.ndarray:
        """Extract hard permutation via Hungarian."""
        with torch.no_grad():
            M = self.compute_affinity()
            cost = -M.cpu().numpy()
        _, col_ind = linear_sum_assignment(cost)
        return col_ind


# ===================================================================
# STE training loop
# ===================================================================


def train_ste_classifier(
    model: STEClassifier,
    train_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 200,
    lr: float = 1e-3,
    perm_lr_factor: float = 1.0,
    tau_init: float = 1.0,
    tau_min: float = 0.1,
    tau_decay: float = 0.98,
    lam_max: float = 0.05,
) -> List[Dict[str, float]]:
    """Train STEClassifier with classification loss + permutation reg."""
    arr_params = [model.feature_embed, model.grid_embed]
    arr_ids = {id(p) for p in arr_params}
    other_params = [p for p in model.parameters() if id(p) not in arr_ids]

    optimizer = torch.optim.Adam([
        {"params": other_params, "lr": lr},
        {"params": arr_params, "lr": lr * perm_lr_factor},
    ])

    history: List[Dict[str, float]] = []
    tau = tau_init

    for epoch in range(num_epochs):
        # Update P_hard from current M at start of each epoch
        model.update_p_hard()

        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        lam = lam_max * (1.0 - (tau - tau_min) / (tau_init - tau_min + 1e-12))
        lam = max(0.0, min(lam_max, lam))

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits, P_soft = model(x, tau=tau, use_gumbel=True)

            cls_loss = F_torch.cross_entropy(logits, y)

            # Permutation entropy regularization
            P_clamped = P_soft.clamp(min=EPSILON)
            perm_reg = -(P_clamped * P_clamped.log()).sum() / P_soft.shape[0]

            loss = cls_loss + lam * perm_reg

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += cls_loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)

        tau = max(tau_min, tau * tau_decay)

        avg_loss = total_loss / total
        train_acc = correct / total
        history.append({"loss": avg_loss, "train_acc": train_acc, "tau": tau})

        if (epoch + 1) % 20 == 0:
            print(f"  [STE] Epoch {epoch + 1}/{num_epochs} | "
                  f"tau={tau:.4f} | loss={avg_loss:.4f} | acc={train_acc:.4f}")

    return history


# ===================================================================
# Latent quality evaluation
# ===================================================================


@torch.no_grad()
def extract_latent(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    model_type: str = "fixed",  # "fixed", "sinkhorn", "ste"
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract latent representations (mu) and labels from test set.

    Returns: (z [N_test, latent_dim], labels [N_test])
    """
    model.eval()
    all_z = []
    all_labels = []

    for x, y in test_loader:
        x = x.to(device)

        if model_type == "fixed":
            # FixedArrangementClassifier: x -> perm -> pad -> reshape -> encode
            m = model
            x_arr = x[:, m.perm]
            if m.N < m.H * m.W:
                x_arr = F_torch.pad(x_arr, (0, m.H * m.W - m.N))
            I = x_arr.reshape(-1, 1, m.H, m.W)
            mu, _ = m.encoder(I)

        elif model_type == "sinkhorn":
            # SinkhornClassifier: soft P at low tau
            m = model
            M = m.compute_affinity()
            P = torch.exp(m.sinkhorn(M, tau=0.1, use_gumbel=False))
            x_arr = x @ P
            if m.N < m.H * m.W:
                x_arr = F_torch.pad(x_arr, (0, m.H * m.W - m.N))
            I = x_arr.reshape(-1, 1, m.H, m.W)
            mu, _ = m.encoder(I)

        elif model_type == "ste":
            # STEClassifier: use P_hard for extraction
            m = model
            if m.P_hard is None:
                m.update_p_hard()
            x_arr = x @ m.P_hard
            if m.N < m.H * m.W:
                x_arr = F_torch.pad(x_arr, (0, m.H * m.W - m.N))
            I = x_arr.reshape(-1, 1, m.H, m.W)
            mu, _ = m.encoder(I)

        else:
            raise ValueError(f"Unknown model_type: {model_type}")

        all_z.append(mu.cpu().numpy())
        all_labels.append(y.numpy())

    return np.concatenate(all_z), np.concatenate(all_labels)


def evaluate_latent_quality(z: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Evaluate latent representation quality via clustering metrics.

    Metrics:
        silhouette: Silhouette score (higher = better-separated clusters)
        ari: Adjusted Rand Index of k-means vs true labels (higher = better)
        calinski: Calinski-Harabasz index (higher = denser, well-separated clusters)
    """
    from sklearn.metrics import silhouette_score, adjusted_rand_score, calinski_harabasz_score
    from sklearn.cluster import KMeans

    n_classes = len(np.unique(labels))

    # Silhouette: how well each sample matches its own cluster vs neighbors
    sil = silhouette_score(z, labels)

    # ARI: k-means agreement with true labels
    km = KMeans(n_clusters=n_classes, random_state=42, n_init=10)
    km_labels = km.fit_predict(z)
    ari = adjusted_rand_score(labels, km_labels)

    # Calinski-Harabasz: ratio of between-cluster to within-cluster dispersion
    ch = calinski_harabasz_score(z, labels)

    return {
        "silhouette": float(sil),
        "ari": float(ari),
        "calinski_harabasz": float(ch),
    }


# ===================================================================
# Main
# ===================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="STE Classification + Latent Quality",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", type=str, default="pbmc3k",
                        choices=["pbmc3k", "mini-tms"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conditions", type=str, default="all",
                        help="Comma-separated: B0,B5_soft,B5_ste or 'all'")
    parser.add_argument("--output_dir", type=str, default="results/ste_classification/")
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

    train_loader, test_loader, n_classes = make_labeled_loaders(data)
    X_train = _get_train_data_numpy(data)
    N = data["n_features"]
    grid_H, grid_W = choose_grid_size(N)

    # Parse conditions
    if args.conditions == "all":
        run_conditions = {"B0", "B5_soft", "B5_ste"}
    else:
        run_conditions = set(args.conditions.split(","))

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict] = {}
    bc = args.base_channels

    # ------------------------------------------------------------------
    # B0: Random arrangement baseline
    # ------------------------------------------------------------------
    if "B0" in run_conditions:
        print(f"\n{'=' * 60}")
        print(f"  B0: Random arrangement (bc={bc})")
        print(f"{'=' * 60}")

        torch.manual_seed(args.seed)
        perm = random_arrangement(N, seed=args.seed)
        model_b0 = FixedArrangementClassifier(
            N=N, n_classes=n_classes, perm=perm,
            grid_H=grid_H, grid_W=grid_W,
            latent_dim=32, base_channels=bc,
        ).to(device)

        t0 = time.time()
        train_fixed_classifier(model_b0, train_loader, device, num_epochs=args.epochs)
        wt = time.time() - t0

        metrics = evaluate_classifier(model_b0, test_loader, device)
        metrics["feature_proximity"] = compute_feature_proximity(X_train, perm, grid_H, grid_W)
        metrics["wall_time"] = wt

        # Latent quality
        z, labels = extract_latent(model_b0, test_loader, device, model_type="fixed")
        latent_met = evaluate_latent_quality(z, labels)
        metrics.update(latent_met)

        results["B0"] = metrics
        print(f"  B0: acc={metrics['accuracy']:.4f}, f1={metrics['macro_f1']:.4f}, "
              f"sil={metrics['silhouette']:.4f}, ari={metrics['ari']:.4f}, "
              f"prox={metrics['feature_proximity']:.2f}")

    # ------------------------------------------------------------------
    # B5_soft: Original SinkhornClassifier (soft P)
    # ------------------------------------------------------------------
    if "B5_soft" in run_conditions:
        print(f"\n{'=' * 60}")
        print(f"  B5_soft: Sinkhorn soft input (bc={bc})")
        print(f"{'=' * 60}")

        torch.manual_seed(args.seed)
        model_b5 = SinkhornClassifier(
            N=N, n_classes=n_classes, d=64, latent_dim=32,
            num_sinkhorn_iters=10, affinity_scale=1.0,
            base_channels=bc,
        ).to(device)

        t0 = time.time()
        train_sinkhorn_classifier(
            model_b5, train_loader, device,
            num_epochs=args.epochs, tau_decay=0.98, tau_min=0.1,
        )
        wt = time.time() - t0

        metrics = evaluate_classifier(model_b5, test_loader, device, is_sinkhorn=True)
        perm = model_b5.harden_permutation()
        metrics["feature_proximity"] = compute_feature_proximity(X_train, perm, grid_H, grid_W)
        metrics["wall_time"] = wt

        # Sparsity
        with torch.no_grad():
            M = model_b5.compute_affinity()
            P_log = model_b5.sinkhorn(M, tau=0.1, use_gumbel=False)
            P = torch.exp(P_log)
            metrics["perm_sparsity"] = float(P.max(dim=1).values.mean().item())

        # Latent quality
        z, labels = extract_latent(model_b5, test_loader, device, model_type="sinkhorn")
        latent_met = evaluate_latent_quality(z, labels)
        metrics.update(latent_met)

        results["B5_soft"] = metrics
        print(f"  B5_soft: acc={metrics['accuracy']:.4f}, f1={metrics['macro_f1']:.4f}, "
              f"sil={metrics['silhouette']:.4f}, ari={metrics['ari']:.4f}, "
              f"prox={metrics['feature_proximity']:.2f}")

    # ------------------------------------------------------------------
    # B5_ste: STE hardened input (NEW)
    # ------------------------------------------------------------------
    if "B5_ste" in run_conditions:
        print(f"\n{'=' * 60}")
        print(f"  B5_ste: STE hardened input (bc={bc})")
        print(f"{'=' * 60}")

        torch.manual_seed(args.seed)
        model_ste = STEClassifier(
            N=N, n_classes=n_classes, d=64, latent_dim=32,
            num_sinkhorn_iters=10, affinity_scale=1.0,
            base_channels=bc,
        ).to(device)

        t0 = time.time()
        train_ste_classifier(
            model_ste, train_loader, device,
            num_epochs=args.epochs, tau_decay=0.98, tau_min=0.1,
        )
        wt = time.time() - t0

        # Evaluate: use P_hard for forward (consistent with training)
        metrics = evaluate_classifier(model_ste, test_loader, device, is_sinkhorn=True)
        perm = model_ste.harden_permutation()
        metrics["feature_proximity"] = compute_feature_proximity(X_train, perm, grid_H, grid_W)
        metrics["wall_time"] = wt

        # Sparsity
        with torch.no_grad():
            M = model_ste.compute_affinity()
            P_soft = model_ste.sinkhorn(M, tau=0.1, use_gumbel=False)
            metrics["perm_sparsity"] = float(P_soft.max(dim=1).values.mean().item())

        # Latent quality
        z, labels = extract_latent(model_ste, test_loader, device, model_type="ste")
        latent_met = evaluate_latent_quality(z, labels)
        metrics.update(latent_met)

        results["B5_ste"] = metrics
        print(f"  B5_ste: acc={metrics['accuracy']:.4f}, f1={metrics['macro_f1']:.4f}, "
              f"sil={metrics['silhouette']:.4f}, ari={metrics['ari']:.4f}, "
              f"prox={metrics['feature_proximity']:.2f}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print(f"\n{'=' * 80}")
    print("  SUMMARY: STE Classification + Latent Quality")
    print(f"{'=' * 80}")
    header = (f"{'Cond':>10} | {'Acc':>7} | {'F1':>7} | {'Sil':>7} | "
              f"{'ARI':>7} | {'CH':>10} | {'Prox':>7} | {'Spar':>7}")
    print(header)
    print("-" * 80)

    for cond, met in results.items():
        acc = met.get("accuracy", 0)
        f1 = met.get("macro_f1", 0)
        sil = met.get("silhouette", 0)
        ari = met.get("ari", 0)
        ch = met.get("calinski_harabasz", 0)
        prox = met.get("feature_proximity", "-")
        spar = met.get("perm_sparsity", "-")
        prox_s = f"{prox:.2f}" if isinstance(prox, float) else str(prox)
        spar_s = f"{spar:.4f}" if isinstance(spar, float) else str(spar)
        print(f"{cond:>10} | {acc:.4f} | {f1:.4f} | {sil:.4f} | "
              f"{ari:.4f} | {ch:>10.1f} | {prox_s:>7} | {spar_s:>7}")

    # Save
    def _clean(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    save_data = {
        "dataset": args.dataset,
        "epochs": args.epochs,
        "base_channels": bc,
        "conditions": {k: {kk: _clean(vv) for kk, vv in v.items()}
                       for k, v in results.items()},
    }
    with open(outdir / "results.json", "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nResults saved to {outdir / 'results.json'}")


if __name__ == "__main__":
    main()
