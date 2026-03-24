"""Experiment 1: Classification with Feature Arrangement.

Tests whether feature arrangement matters for cell-type classification
(as opposed to reconstruction, where it was shown to be irrelevant).

The Conv encoder maps feature images to a latent space, followed by
a classification head (FC -> softmax). Tests arrangements B0 (random),
B3b (UMAP), and B5 (Sinkhorn learnable) at multiple capacity levels.

Usage:
    python experiments/run_classification.py --method all --base_channels 32
    python experiments/run_classification.py --method B5 --base_channels 8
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
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from src.models.sinkhorn_vae import (
    Encoder,
    SinkhornVAE,
    choose_grid_size,
    EPSILON,
)
from src.data.loaders import load_pbmc3k, load_mini_tms
from experiments.run_experiment import (
    random_arrangement,
    umap_arrangement,
    _get_train_data_numpy,
)


# ===================================================================
# Classification models
# ===================================================================


class FixedArrangementClassifier(nn.Module):
    """Conv classifier with fixed feature arrangement.

    Architecture: feature image [B,1,H,W] -> Conv encoder -> FC -> logits [B,C]

    Uses the same Encoder as the VAE experiments for fair comparison,
    but replaces the VAE (mu, logvar) with a single classification head.
    """

    def __init__(
        self,
        N: int,
        n_classes: int,
        perm: np.ndarray,
        grid_H: Optional[int] = None,
        grid_W: Optional[int] = None,
        latent_dim: int = 32,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        self.N = N
        if grid_H is None or grid_W is None:
            grid_H, grid_W = choose_grid_size(N)
        self.H = grid_H
        self.W = grid_W

        self.register_buffer("perm", torch.from_numpy(np.asarray(perm, dtype=np.int64)))
        self.encoder = Encoder(self.H, self.W, latent_dim, base_channels)
        # Classification head: use mu output from encoder -> FC -> classes
        self.classifier = nn.Linear(latent_dim, n_classes)

        n_params = sum(p.numel() for p in self.parameters())
        print(f"FixedArrangementClassifier: N={N}, classes={n_classes}, "
              f"grid={self.H}x{self.W}, base_ch={base_channels}, params={n_params:,}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: arrange -> pad -> reshape -> encode -> classify.

        Returns: logits [B, n_classes]
        """
        x_arr = x[:, self.perm]
        if self.N < self.H * self.W:
            x_arr = F_torch.pad(x_arr, (0, self.H * self.W - self.N))
        I = x_arr.reshape(-1, 1, self.H, self.W)
        mu, _ = self.encoder(I)  # Use mu as features (ignore logvar)
        return self.classifier(mu)


class SinkhornClassifier(nn.Module):
    """Conv classifier with Sinkhorn learnable arrangement.

    Like SinkhornVAE but replaces the decoder with a classification head.
    The arrangement is learned end-to-end via Gumbel-Sinkhorn permutation.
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
        self.recon_mask: torch.Tensor
        self.N = N
        self.d = d
        self.num_sinkhorn_iters = num_sinkhorn_iters
        self.affinity_scale = affinity_scale
        self.H, self.W = choose_grid_size(N)

        # Learnable embeddings
        self.feature_embed = nn.Parameter(torch.randn(N, d) * 1.0)
        self.grid_embed = nn.Parameter(torch.randn(N, d) * 1.0)

        # Encoder + classifier
        self.encoder = Encoder(self.H, self.W, latent_dim, base_channels)
        self.classifier = nn.Linear(latent_dim, n_classes)

        # Mask for valid pixels
        mask = torch.zeros(1, 1, self.H, self.W)
        for i in range(N):
            r, c = divmod(i, self.W)
            mask[0, 0, r, c] = 1.0
        self.register_buffer("recon_mask", mask)

        n_params = sum(p.numel() for p in self.parameters())
        print(f"SinkhornClassifier: N={N}, classes={n_classes}, "
              f"grid={self.H}x{self.W}, d={d}, base_ch={base_channels}, params={n_params:,}")

    def compute_affinity(self) -> torch.Tensor:
        return self.feature_embed @ self.grid_embed.T * self.affinity_scale

    def sinkhorn(self, M: torch.Tensor, tau: float, use_gumbel: bool = False) -> torch.Tensor:
        """Log-domain Sinkhorn. Returns log(P) [N, N]."""
        log_alpha = M / tau
        if use_gumbel:
            G = -torch.log(-torch.log(torch.rand_like(log_alpha) + EPSILON) + EPSILON)
            log_alpha = log_alpha + G

        for _ in range(self.num_sinkhorn_iters):
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
            log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=0, keepdim=True)

        return log_alpha

    def forward(
        self, x: torch.Tensor, tau: float = 1.0, use_gumbel: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Returns: (logits [B, C], P [N, N])
        """
        M = self.compute_affinity()
        P_log = self.sinkhorn(M, tau, use_gumbel)
        P = torch.exp(P_log)

        # Apply soft permutation: x_arr = x @ P  [B, N] @ [N, N] -> [B, N]
        x_arr = x @ P

        # Pad + reshape
        if self.N < self.H * self.W:
            x_arr = F_torch.pad(x_arr, (0, self.H * self.W - self.N))
        I = x_arr.reshape(-1, 1, self.H, self.W)

        # Encode + classify
        mu, _ = self.encoder(I)
        logits = self.classifier(mu)

        return logits, P

    def harden_permutation(self) -> np.ndarray:
        """Extract hard permutation via Hungarian algorithm."""
        with torch.no_grad():
            M = self.compute_affinity()
            P_log = self.sinkhorn(M, tau=0.01, use_gumbel=False)
            P = torch.exp(P_log).cpu().numpy()
        _, col_ind = linear_sum_assignment(-P)
        return col_ind


# ===================================================================
# Training and evaluation
# ===================================================================


def make_labeled_loaders(
    data: dict,
    batch_size: int = 256,
) -> Tuple[DataLoader, DataLoader, int]:
    """Create train/test DataLoaders with labels for classification.

    Uses the 'labels' array from the data dict (per-cell labels).

    Returns: (train_loader, test_loader, n_classes)
    """
    all_labels = data["labels"]

    X_train = _get_train_data_numpy(data)
    splits = data["splits"]
    unique_types = sorted(data["cell_types"])

    # Get labels for train and test splits
    train_idx = splits["train"]
    test_idx = splits["test"]
    train_labels = all_labels[train_idx]
    test_labels = all_labels[test_idx]

    # Encode labels as integers
    label_map = {t: i for i, t in enumerate(unique_types)}
    y_train = np.array([label_map[t] for t in train_labels])
    y_test = np.array([label_map[t] for t in test_labels])
    n_classes = len(unique_types)

    # Get test data from existing loader
    X_test_tensor = data["test_loader"].dataset.tensors[0]  # type: ignore[union-attr]

    train_ds = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long(),
    )
    test_ds = TensorDataset(
        X_test_tensor,
        torch.from_numpy(y_test).long(),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    print(f"  Classification: {n_classes} classes, "
          f"train={len(y_train)}, test={len(y_test)}")

    return train_loader, test_loader, n_classes


def train_fixed_classifier(
    model: FixedArrangementClassifier,
    train_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 200,
    lr: float = 1e-3,
) -> List[Dict[str, float]]:
    """Train a FixedArrangementClassifier with cross-entropy loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: List[Dict[str, float]] = []

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F_torch.cross_entropy(logits, y)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item() * x.size(0)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += x.size(0)

        avg_loss = total_loss / total
        train_acc = correct / total
        history.append({"loss": avg_loss, "train_acc": train_acc})

        if (epoch + 1) % 20 == 0:
            print(f"  [Fixed] Epoch {epoch + 1}/{num_epochs} | "
                  f"loss={avg_loss:.4f} | acc={train_acc:.4f}")

    return history


def train_sinkhorn_classifier(
    model: SinkhornClassifier,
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
    """Train a SinkhornClassifier with cross-entropy + permutation reg."""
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
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        lam = lam_max * (1.0 - (tau - tau_min) / (tau_init - tau_min + 1e-12))
        lam = max(0.0, min(lam_max, lam))

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits, P = model(x, tau=tau, use_gumbel=True)

            # Classification loss
            cls_loss = F_torch.cross_entropy(logits, y)

            # Permutation entropy regularization (encourage sharpening)
            P_clamped = P.clamp(min=EPSILON)
            perm_reg = -(P_clamped * P_clamped.log()).sum() / P.shape[0]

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
            print(f"  [Sinkhorn] Epoch {epoch + 1}/{num_epochs} | "
                  f"tau={tau:.4f} | loss={avg_loss:.4f} | acc={train_acc:.4f}")

    return history


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    is_sinkhorn: bool = False,
) -> Dict[str, float]:
    """Evaluate classifier on test set."""
    model.eval()
    all_preds = []
    all_labels = []

    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        if is_sinkhorn:
            logits, _ = model(x, tau=0.1, use_gumbel=False)  # type: ignore[call-arg]
        else:
            logits = model(x)
        all_preds.append(logits.argmax(dim=1).cpu())
        all_labels.append(y.cpu())

    preds = torch.cat(all_preds).numpy()
    labels = torch.cat(all_labels).numpy()

    n_classes = int(labels.max()) + 1
    accuracy = float((preds == labels).mean())

    # Per-class F1
    f1_per_class = []
    for c in range(n_classes):
        tp = ((preds == c) & (labels == c)).sum()
        fp = ((preds == c) & (labels != c)).sum()
        fn = ((preds != c) & (labels == c)).sum()
        precision = tp / (tp + fp + 1e-12)
        recall = tp / (tp + fn + 1e-12)
        f1 = 2 * precision * recall / (precision + recall + 1e-12)
        f1_per_class.append(float(f1))

    macro_f1 = float(np.mean(f1_per_class))

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
    }


def compute_feature_proximity(
    X_train: np.ndarray,
    perm: np.ndarray,
    grid_H: int,
    grid_W: int,
    k: int = 10,
) -> float:
    """Mean grid distance between top-k correlated feature pairs."""
    N = X_train.shape[1]
    corr = np.abs(np.nan_to_num(np.corrcoef(X_train.T), nan=0.0))
    np.fill_diagonal(corr, 0.0)

    grid_positions = np.zeros((N, 2), dtype=np.float64)
    for i in range(N):
        slot = perm[i]
        grid_positions[i] = [slot // grid_W, slot % grid_W]

    total_dist = 0.0
    for i in range(N):
        top_k_idx = np.argpartition(corr[i], -k)[-k:]
        dists = np.sqrt(((grid_positions[i] - grid_positions[top_k_idx]) ** 2).sum(axis=1))
        total_dist += dists.mean()

    return total_dist / N


# ===================================================================
# Main
# ===================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Classification with Feature Arrangement")
    parser.add_argument("--method", type=str, default="all",
                        choices=["B0", "B3b", "B5", "all"])
    parser.add_argument("--dataset", type=str, default="pbmc3k",
                        choices=["pbmc3k", "mini-tms"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--base_channels", type=int, default=32,
                        help="Comma-separated list or single int. E.g., 8 or 4,8,16,32")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="results/classification/")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    if args.dataset == "mini-tms":
        data = load_mini_tms(n_top_genes=2000, seed=args.seed, batch_size=256)
    else:
        data = load_pbmc3k(n_top_genes=2000, seed=args.seed, batch_size=256)
    train_loader, test_loader, n_classes = make_labeled_loaders(data)
    X_train = _get_train_data_numpy(data)
    N = data["n_features"]
    grid_H, grid_W = choose_grid_size(N)

    methods = ["B0", "B3b", "B5"] if args.method == "all" else [args.method]

    # Parse base_channels (could be comma-separated)
    bc_str = str(args.base_channels)
    if "," in bc_str:
        bc_list = [int(x) for x in bc_str.split(",")]
    else:
        bc_list = [int(bc_str)]

    all_results: Dict[str, Dict[str, object]] = {}

    for bc in bc_list:
        for method in methods:
            key = f"bc{bc}_{method}"
            print(f"\n{'=' * 60}")
            print(f"  {method} | base_channels={bc}")
            print(f"{'=' * 60}")

            torch.manual_seed(args.seed)
            np.random.seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed)

            t0 = time.time()

            if method == "B5":
                model = SinkhornClassifier(
                    N=N, n_classes=n_classes, d=64, latent_dim=32,
                    num_sinkhorn_iters=10, affinity_scale=1.0,
                    base_channels=bc,
                ).to(device)

                history = train_sinkhorn_classifier(
                    model, train_loader, device,
                    num_epochs=args.epochs,
                    tau_decay=0.98, tau_min=0.1,
                )
                metrics = evaluate_classifier(model, test_loader, device, is_sinkhorn=True)

                # Get hardened permutation
                perm = model.harden_permutation()
                metrics["feature_proximity"] = compute_feature_proximity(
                    X_train, perm, grid_H, grid_W, k=10
                )

                # Sparsity
                with torch.no_grad():
                    M = model.compute_affinity()
                    P_log = model.sinkhorn(M, tau=0.1, use_gumbel=False)
                    P = torch.exp(P_log)
                    metrics["perm_sparsity"] = float(P.max(dim=1).values.mean().item())

            else:
                # Fixed arrangement
                if method == "B0":
                    perm = random_arrangement(N, seed=args.seed)
                elif method == "B3b":
                    perm = umap_arrangement(X_train, grid_H, grid_W, seed=args.seed)
                else:
                    raise ValueError(f"Unknown method: {method}")

                model_fixed = FixedArrangementClassifier(
                    N=N, n_classes=n_classes, perm=perm,
                    grid_H=grid_H, grid_W=grid_W,
                    latent_dim=32, base_channels=bc,
                ).to(device)

                history = train_fixed_classifier(
                    model_fixed, train_loader, device,
                    num_epochs=args.epochs,
                )
                metrics = evaluate_classifier(model_fixed, test_loader, device)

                metrics["feature_proximity"] = compute_feature_proximity(
                    X_train, perm, grid_H, grid_W, k=10
                )

            elapsed = time.time() - t0
            metrics["wall_time"] = elapsed

            print(f"\n  {method} (bc={bc}) complete ({elapsed:.1f}s)")
            print(f"    accuracy: {metrics['accuracy']:.4f}")
            print(f"    macro_f1: {metrics['macro_f1']:.4f}")
            print(f"    feature_proximity: {metrics.get('feature_proximity', 'N/A')}")

            all_results[key] = metrics

            # Save individual
            outdir = Path(args.output_dir) / f"bc{bc}" / method
            outdir.mkdir(parents=True, exist_ok=True)
            save_met = {k: float(v) if hasattr(v, '__float__') else v
                        for k, v in metrics.items()}
            with open(outdir / "metrics.json", "w") as f:
                json.dump(save_met, f, indent=2)

    # Summary
    print(f"\n{'=' * 60}")
    print("  SUMMARY: Classification Results")
    print(f"{'=' * 60}")
    print(f"{'Key':>15} | {'Accuracy':>10} | {'Macro F1':>10} | {'Proximity':>10}")
    print("-" * 55)
    for key, met in all_results.items():
        acc = met["accuracy"]
        f1 = met["macro_f1"]
        prox = met.get("feature_proximity", "-")
        acc_s = f"{acc:.4f}" if isinstance(acc, float) else str(acc)
        f1_s = f"{f1:.4f}" if isinstance(f1, float) else str(f1)
        prox_s = f"{prox:.2f}" if isinstance(prox, float) else str(prox)
        print(f"{key:>15} | {acc_s:>10} | {f1_s:>10} | {prox_s:>10}")

    # Save summary
    outdir = Path(args.output_dir)
    with open(outdir / "summary.json", "w") as f:
        save_all = {}
        for k, v in all_results.items():
            save_all[k] = {kk: float(vv) if hasattr(vv, '__float__') else vv
                           for kk, vv in v.items()}
        json.dump(save_all, f, indent=2)
    print(f"\nSummary saved to {outdir / 'summary.json'}")


if __name__ == "__main__":
    main()
