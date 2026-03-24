"""Sinkhorn-Knopp Feature Arrangement + Convolutional VAE (v1.1)

Learns a soft permutation of features into a 2D grid via log-domain
Sinkhorn-Knopp iterations on a learnable affinity matrix, then
reconstructs through a convolutional VAE. The reconstruction signal
drives the permutation module to discover meaningful feature topology.

v1.1 improvements over v1.0:
  - Log-domain Sinkhorn for numerical stability (derivation S3.5)
  - Configurable decoder activation (sigmoid | identity)
  - Gumbel noise from epoch 0 (caller-controlled)
  - Standardized EPSILON = 1e-12
  - Optional L2 normalization of embeddings
  - Spectral initialization from correlation matrix
  - Masked evaluation (MSE/MAE only on valid feature positions)
  - Per-gene R^2 in evaluation
  - Lambda schedule support in compute_loss

Mathematical references: docs/derivations/feature-arrange.md
"""

import math
from typing import Dict, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
EPSILON = 1e-12  # single epsilon used throughout (v1.1 standardization)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------
def choose_grid_size(N: int, align_to: int = 16) -> Tuple[int, int]:
    """Choose H, W such that H*W >= N and H ~ W, aligned to *align_to*."""
    side = math.ceil(math.sqrt(N))
    if align_to > 1:
        side = math.ceil(side / align_to) * align_to
    return side, side


# ---------------------------------------------------------------------------
# Encoder / Decoder
# ---------------------------------------------------------------------------
class Encoder(nn.Module):
    """Convolutional encoder that maps a [B, 1, H, W] image to (mu, log_var).

    Architecture:
        Conv2d(stride=2) + BN + ReLU  x num_layers
        -> flatten -> fc_mu, fc_logvar

    Tensor shapes (example H=W=32, latent_dim=32, num_layers=4):
        Layer  0: [B,   1, 32, 32] -> [B,  32, 16, 16]
        Layer  1: [B,  32, 16, 16] -> [B,  64,  8,  8]
        Layer  2: [B,  64,  8,  8] -> [B, 128,  4,  4]
        Layer  3: [B, 128,  4,  4] -> [B, 256,  2,  2]
        Flatten : [B, 256*2*2] = [B, 1024]
        fc_mu   : [B, 1024] -> [B, 32]
        fc_logvar: [B, 1024] -> [B, 32]
    """

    def __init__(self, H: int, W: int, latent_dim: int, base_channels: int = 32) -> None:
        super().__init__()
        num_layers = min(4, int(math.log2(min(H, W))))
        max_ch = base_channels * 8  # default 256; for base_channels=4 -> 32
        channels = [1] + [min(base_channels * (2 ** i), max_ch) for i in range(num_layers)]

        self.h_out = H // (2 ** num_layers)
        self.w_out = W // (2 ** num_layers)
        self.last_ch = channels[-1]

        layers = []
        for i in range(num_layers):
            layers += [
                nn.Conv2d(channels[i], channels[i + 1], 3, stride=2, padding=1),
                nn.BatchNorm2d(channels[i + 1]),
                nn.ReLU(),
            ]
        self.conv_layers = nn.Sequential(*layers)

        flat_dim = self.last_ch * self.h_out * self.w_out
        self.fc_mu = nn.Linear(flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, latent_dim)

    def forward(self, I: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # I: [B, 1, H, W] -> h: [B, flat_dim] -> (mu, log_var): [B, latent_dim]
        h = self.conv_layers(I).flatten(start_dim=1)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    """Convolutional decoder that maps z to a [B, 1, H, W] reconstruction.

    Architecture:
        fc -> reshape -> (ConvTranspose2d + BN + ReLU) x (num_layers-1)
                       -> ConvTranspose2d + activation

    Tensor shapes (example H=W=32, latent_dim=32, num_layers=4):
        fc      : [B, 32] -> [B, 1024]
        Reshape : [B, 1024] -> [B, 256, 2, 2]
        Layer  0: [B, 256, 2, 2] -> [B, 128, 4, 4]  + BN + ReLU
        Layer  1: [B, 128, 4, 4] -> [B,  64, 8, 8]  + BN + ReLU
        Layer  2: [B,  64, 8, 8] -> [B,  32, 16,16]  + BN + ReLU
        Layer  3: [B,  32,16,16] -> [B,   1, 32,32]  + activation

    Args:
        decoder_activation: 'sigmoid' for [0,1] data (e.g. scRNA-seq scaled
            to unit interval), 'identity' for z-scored / unbounded data.
    """

    def __init__(
        self,
        H: int,
        W: int,
        latent_dim: int,
        decoder_activation: Literal["sigmoid", "identity"] = "sigmoid",
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        num_layers = min(4, int(math.log2(min(H, W))))
        max_ch = base_channels * 8
        channels = [1] + [min(base_channels * (2 ** i), max_ch) for i in range(num_layers)]
        channels_dec = channels[::-1]  # e.g. [256, 128, 64, 32, 1]

        self.h_out = H // (2 ** num_layers)
        self.w_out = W // (2 ** num_layers)
        self.first_ch = channels_dec[0]

        flat_dim = self.first_ch * self.h_out * self.w_out
        self.fc = nn.Linear(latent_dim, flat_dim)

        layers = []
        for i in range(num_layers):
            layers.append(
                nn.ConvTranspose2d(
                    channels_dec[i],
                    channels_dec[i + 1],
                    3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                )
            )
            if i < num_layers - 1:
                layers += [nn.BatchNorm2d(channels_dec[i + 1]), nn.ReLU()]
            else:
                # Final layer activation -- configurable (v1.1)
                if decoder_activation == "sigmoid":
                    layers.append(nn.Sigmoid())
                elif decoder_activation == "identity":
                    layers.append(nn.Identity())
                else:
                    raise ValueError(
                        f"Unknown decoder_activation: {decoder_activation!r}. "
                        "Expected 'sigmoid' or 'identity'."
                    )
        self.deconv_layers = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, latent_dim] -> [B, 1, H, W]
        h = self.fc(z).reshape(-1, self.first_ch, self.h_out, self.w_out)
        return self.deconv_layers(h)


# ---------------------------------------------------------------------------
# SinkhornVAE (v1.1)
# ---------------------------------------------------------------------------
class SinkhornVAE(nn.Module):
    """Feature-arrangement convolutional VAE with log-domain Sinkhorn.

    Key changes from v1.0 (see docs/derivations/feature-arrange.md):
      1. Log-domain Sinkhorn (S3.5) -- default, numerically stable in float32
      2. Configurable decoder activation
      3. Optional L2-normalization of embeddings before affinity
      4. Spectral initialization from correlation matrix
      5. Gumbel noise controlled purely by caller (no internal epoch logic)
      6. Standardized EPSILON = 1e-12

    The public forward signature is backward-compatible with v1.0:
        forward(x, tau, use_gumbel) -> (I, I_hat, mu, log_var, P)

    Attributes:
        recon_mask: Valid-pixel mask [1, 1, H, W] (registered buffer).

    Args:
        N: Number of features (genes).
        d: Embedding dimension for feature / grid embeddings.
        latent_dim: VAE latent space dimension.
        num_sinkhorn_iters: Number of Sinkhorn normalization iterations.
        decoder_activation: 'sigmoid' | 'identity'.
        normalize_embeddings: If True, L2-normalize rows of E_feat and E_grid
            before computing affinity M. This bounds ||M||_inf and prevents
            numerical blow-up.  See derivation S2.
        affinity_scale: Scale factor for the affinity matrix. Default None
            uses 1/sqrt(d) (transformer-style scaling). Set to 1.0 to use
            raw dot products (recommended when embeddings are small).
    """

    def __init__(
        self,
        N: int,
        d: int = 64,
        latent_dim: int = 32,
        num_sinkhorn_iters: int = 10,
        decoder_activation: Literal["sigmoid", "identity"] = "sigmoid",
        normalize_embeddings: bool = False,
        affinity_scale: Optional[float] = None,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        self.recon_mask: torch.Tensor  # [1, 1, H, W] set by register_buffer
        self.N = N
        self.d = d
        self.num_sinkhorn_iters = num_sinkhorn_iters
        self.normalize_embeddings = normalize_embeddings
        self.affinity_scale = affinity_scale if affinity_scale is not None else (1.0 / math.sqrt(d))
        self.H, self.W = choose_grid_size(N)

        # Learnable feature & grid embeddings  [F, d] each
        self.feature_embed = nn.Parameter(torch.randn(N, d) * 0.01)
        self.grid_embed = nn.Parameter(torch.randn(N, d) * 0.01)

        # Convolutional VAE
        self.encoder = Encoder(self.H, self.W, latent_dim, base_channels)
        self.decoder = Decoder(self.H, self.W, latent_dim, decoder_activation, base_channels)

        # Precompute valid-pixel mask for reconstruction loss  [1, 1, H, W]
        mask = torch.zeros(1, 1, self.H, self.W)
        for i in range(N):
            r, c = divmod(i, self.W)
            mask[0, 0, r, c] = 1.0
        self.register_buffer("recon_mask", mask)

        print(
            f"SinkhornVAE: N={N}, grid={self.H}x{self.W}={self.H * self.W}, "
            f"pad={self.H * self.W - N}, d={d}, latent={latent_dim}, "
            f"activation={decoder_activation}, "
            f"normalize_embeddings={normalize_embeddings}"
        )

    # ----- affinity ----------------------------------------------------------

    def compute_affinity(self) -> torch.Tensor:
        """Compute affinity matrix M = E_feat @ E_grid^T / sqrt(d).

        Eq. (2.1): M_ij = <e_i^feat, e_j^grid> / sqrt(d)

        Returns:
            M: [F, F] affinity matrix.
        """
        e_feat = self.feature_embed  # [F, d]
        e_grid = self.grid_embed  # [F, d]

        if self.normalize_embeddings:
            # L2-normalize rows -> dot products in [-1, 1]
            # This bounds M values to [-1/sqrt(d), 1/sqrt(d)] * sqrt(d) = [-1, 1]
            # after the 1/sqrt(d) scaling, preventing numerical issues.
            e_feat = F.normalize(e_feat, p=2, dim=1)
            e_grid = F.normalize(e_grid, p=2, dim=1)

        # M: [F, F],  M_ij = <e_feat_i, e_grid_j> * scale
        return e_feat @ e_grid.T * self.affinity_scale

    # ----- sinkhorn ----------------------------------------------------------

    def sinkhorn(
        self,
        M: torch.Tensor,
        tau: float,
        num_iters: int,
        use_gumbel: bool = False,
    ) -> torch.Tensor:
        """Log-domain Sinkhorn-Knopp iteration (derivation S3.5).

        Steps:
          1. Optionally add Gumbel noise: M_tilde = M + G  (Eq. 4.2)
          2. log_S^(0) = M_tilde / tau                     (Eq. 3.5.1)
          3. For l in 0..L-1:
             log_S -= logsumexp(log_S, dim=1)  [row norm]  (Eq. 3.6)
             log_S -= logsumexp(log_S, dim=0)  [col norm]  (Eq. 3.7)
          4. P = exp(log_S)                                 (Eq. 3.8)

        Args:
            M: [F, F] affinity matrix.
            tau: Temperature (> 0). Lower = harder permutation.
            num_iters: Number of Sinkhorn iterations.
            use_gumbel: Whether to inject Gumbel noise for exploration.

        Returns:
            P: [F, F] doubly-stochastic (soft permutation) matrix.
        """
        # (v1.1) Gumbel noise is controlled entirely by caller --
        # no internal epoch-based logic.
        if use_gumbel and self.training:
            # Eq. (4.1): G_ij = -log(-log(U_ij)),  U ~ Uniform(0,1)
            U = torch.rand_like(M).clamp(EPSILON, 1.0)
            G = -torch.log(-torch.log(U))
            M = M + G

        # Step 3.5.1: initialize in log domain
        # log_S: [F, F]
        log_S = M / tau

        # Steps 3.5.2 / 3.5.3: alternate row and column normalization
        # in log domain using logsumexp for numerical stability.
        for _ in range(num_iters):
            # Row normalization (Eq. 3.6):
            #   log_S_ij -= logsumexp_k(log_S_ik)
            log_S = log_S - torch.logsumexp(log_S, dim=1, keepdim=True)
            # Column normalization (Eq. 3.7):
            #   log_S_ij -= logsumexp_k(log_S_kj)
            log_S = log_S - torch.logsumexp(log_S, dim=0, keepdim=True)

        # Step 3.5.4: P = exp(log_S)  (Eq. 3.8)
        # After Sinkhorn normalization, log_S values are in (-inf, 0],
        # so exp is safe (no overflow).
        P = torch.exp(log_S)

        return P

    # ----- reparameterize ----------------------------------------------------

    def reparameterize(
        self, mu: torch.Tensor, log_var: torch.Tensor
    ) -> torch.Tensor:
        """VAE reparameterization trick: z = mu + sigma * eps."""
        std = torch.exp(0.5 * log_var)
        return mu + std * torch.randn_like(std)

    # ----- forward -----------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        tau: float = 1.0,
        use_gumbel: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full forward pass.

        Tensor shapes (N features, grid H x W, batch B, latent K):
            x       : [B, N]
            M       : [N, N]          (affinity)
            P       : [N, N]          (soft permutation)
            x_perm  : [B, N]          = x @ P  (Eq. 5.1)
            x_padded: [B, H*W]        (zero-padded)
            I       : [B, 1, H, W]    (feature image)
            mu      : [B, K]
            log_var : [B, K]
            z       : [B, K]
            I_hat   : [B, 1, H, W]    (reconstruction)

        Args:
            x: Input features [B, N].
            tau: Sinkhorn temperature.
            use_gumbel: Inject Gumbel noise (caller-controlled, v1.1).

        Returns:
            (I, I_hat, mu, log_var, P) -- backward-compatible with v1.0.
        """
        # Affinity -> soft permutation
        M = self.compute_affinity()  # [N, N]
        P = self.sinkhorn(M, tau, self.num_sinkhorn_iters, use_gumbel)  # [N, N]

        # Feature arrangement: x_perm = x @ P  (Eq. 5.1)
        # x: [B, N],  P: [N, N]  ->  x_perm: [B, N]
        x_perm = x @ P

        # Pad to grid size if needed  [B, N] -> [B, H*W]
        if self.N < self.H * self.W:
            x_perm = F.pad(x_perm, (0, self.H * self.W - self.N))

        # Reshape to image  [B, H*W] -> [B, 1, H, W]
        I = x_perm.reshape(-1, 1, self.H, self.W)

        # VAE encode -> reparameterize -> decode
        mu, log_var = self.encoder(I)
        z = self.reparameterize(mu, log_var)
        I_hat = self.decoder(z)

        return I, I_hat, mu, log_var, P

    # ----- spectral initialization -------------------------------------------

    def init_from_correlation(self, corr_matrix: torch.Tensor) -> None:
        """Initialize embeddings from a correlation matrix (v1.1).

        E_feat is initialized from the top-d eigenvectors of *corr_matrix*.
        E_grid is initialized from sinusoidal 2D positional encoding on
        the H x W grid.

        This gives the Sinkhorn operator a warm start: features that are
        highly correlated will have similar embeddings, and grid positions
        that are spatially close will have similar embeddings, so the
        initial affinity already encourages correlated features to be
        placed nearby on the grid.

        Args:
            corr_matrix: [N, N] feature correlation matrix (symmetric).
        """
        N, d = self.N, self.d

        # --- E_feat from spectral decomposition of corr_matrix ---
        # Use eigendecomposition (symmetric matrix -> real eigenvalues).
        # torch.linalg.eigh returns eigenvalues in ascending order;
        # we want the top-d, so take the last d columns.
        eigenvalues, eigenvectors = torch.linalg.eigh(corr_matrix.float())
        # eigenvectors: [N, N],  take last d columns -> [N, d]
        top_d = min(d, N)
        e_feat = eigenvectors[:, -top_d:]  # [N, top_d]
        # If d > N, pad with small random noise
        if d > N:
            padding = torch.randn(N, d - N, device=corr_matrix.device) * 0.01
            e_feat = torch.cat([e_feat, padding], dim=1)
        # Scale by sqrt of eigenvalues for a meaningful initialization
        scales = eigenvalues[-top_d:].clamp(min=0).sqrt()
        e_feat = e_feat * scales.unsqueeze(0)

        with torch.no_grad():
            self.feature_embed.copy_(e_feat)

        # --- E_grid from sinusoidal 2D positional encoding ---
        # For each of the N grid positions (row-major), compute
        # d-dimensional sinusoidal encoding.
        grid_pos = torch.zeros(N, d)
        positions = torch.arange(N, dtype=torch.float32)
        rows = positions // self.W  # [N]
        cols = positions % self.W   # [N]

        # Use half the dimensions for row encoding, half for column
        half_d = d // 2
        # Frequency bands: 1 / (10000^(2i/d))
        dim_indices = torch.arange(half_d, dtype=torch.float32)
        freqs = 1.0 / (10000.0 ** (2.0 * dim_indices / d))  # [half_d]

        # Row encoding: sin/cos alternating
        row_angles = rows.unsqueeze(1) * freqs.unsqueeze(0)  # [N, half_d]
        # Column encoding
        col_angles = cols.unsqueeze(1) * freqs.unsqueeze(0)  # [N, half_d]

        # Interleave sin and cos for row/col
        # First half_d dims: row encoding (sin for even, cos for odd)
        grid_pos[:, 0:half_d:2] = torch.sin(row_angles[:, 0: (half_d + 1) // 2])
        grid_pos[:, 1:half_d:2] = torch.cos(col_angles[:, 0: half_d // 2])
        # Second half_d dims: column encoding
        if d > half_d:
            remaining = d - half_d
            grid_pos[:, half_d + 0::2] = torch.sin(
                col_angles[:, 0: (remaining + 1) // 2]
            )
            grid_pos[:, half_d + 1::2] = torch.cos(
                row_angles[:, 0: remaining // 2]
            )

        with torch.no_grad():
            self.grid_embed.copy_(grid_pos.to(self.grid_embed.device))

    # ----- hard permutation utilities ----------------------------------------

    def harden_permutation(self) -> Tuple[np.ndarray, np.ndarray]:
        """Replace soft permutation with the optimal hard assignment.

        Uses the Hungarian algorithm on the negative affinity (= cost).
        Registers the hard permutation as a buffer ``P_hard``.
        """
        with torch.no_grad():
            M = self.compute_affinity()
            from scipy.optimize import linear_sum_assignment

            cost = -M.cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost)
            P_hard = torch.zeros(
                self.N, self.N, device=self.feature_embed.device
            )
            P_hard[row_ind, col_ind] = 1.0
            self.register_buffer("P_hard", P_hard)
        return row_ind, col_ind

    def get_feature_order(self) -> np.ndarray:
        """Return the feature -> grid position assignment (hard)."""
        with torch.no_grad():
            M = self.compute_affinity()
        from scipy.optimize import linear_sum_assignment

        cost = -M.cpu().numpy()
        _, col_ind = linear_sum_assignment(cost)
        return col_ind


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------
def compute_loss(
    I: torch.Tensor,
    I_hat: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
    P: torch.Tensor,
    mask: torch.Tensor,
    beta: float = 1.0,
    lam: float = 0.01,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute total VAE + permutation loss.

    Loss = L_recon + beta * L_KL + lam * L_entropy   (Eq. 6.5)

    v1.1 changes:
      - EPSILON standardized to 1e-12
      - ``lam`` accepted as a parameter (caller handles scheduling via
        Eq. 6.4 or any other strategy)

    Args:
        I: Ground-truth feature image [B, 1, H, W].
        I_hat: Reconstructed image [B, 1, H, W].
        mu: Encoder mean [B, K].
        log_var: Encoder log-variance [B, K].
        P: Soft permutation matrix [F, F].
        mask: Valid-pixel mask [1, 1, H, W].
        beta: KL weight.
        lam: Entropy regularization weight.  Caller may schedule this
            (e.g. Eq. 6.4: lam_t = lam_max * (1 - (tau_t - tau_min)/(tau_0 - tau_min))).

    Returns:
        (total_loss, loss_dict) where loss_dict has string keys ->
        float values for logging.
    """
    # --- Masked reconstruction loss (Eq. 6.1) ---
    # Sum over valid feature positions per sample, mean over batch.
    # This matches the KL convention (sum over K dims, mean over batch).
    diff_sq = (I_hat - I) ** 2
    recon_loss = (diff_sq * mask).sum(dim=(1, 2, 3)).mean()

    # --- KL divergence (Eq. 6.2) ---
    kl_loss = -0.5 * torch.mean(
        torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1)
    )

    # --- Permutation entropy regularization (Eq. 6.3) ---
    # H(P) = -(1/F) sum_i sum_j P_ij log(P_ij)
    # Minimizing this encourages one-hot (hard) assignments.
    perm_reg = -(P * torch.log(P + EPSILON)).sum() / P.shape[0]

    total_loss = recon_loss + beta * kl_loss + lam * perm_reg

    return total_loss, {
        "total": total_loss.item(),
        "recon": recon_loss.item(),
        "kl": kl_loss.item(),
        "perm_reg": perm_reg.item(),
    }


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def train_sinkhorn_vae(
    model: SinkhornVAE,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_epochs: int = 100,
    lr: float = 1e-3,
    beta: float = 1.0,
    lam: float = 0.01,
    tau_init: float = 1.0,
    tau_min: float = 0.1,
    tau_decay: float = 0.995,
    use_gumbel: bool = False,
    lam_schedule: Optional[str] = None,
    lam_max: Optional[float] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> list:
    """Train the SinkhornVAE model.

    v1.1 changes:
      - ``use_gumbel`` is a boolean flag controlled by caller (no internal
        epoch >= 50 logic).  When True, Gumbel noise is added from epoch 0.
      - ``lam_schedule``: if ``'tau_linear'``, lambda is scheduled according
        to Eq. 6.4:  lam_t = lam_max * (1 - (tau_t - tau_min) / (tau_0 - tau_min))
        If None, a constant ``lam`` is used.
      - ``lam_max``: maximum lambda for the schedule (required if
        lam_schedule is not None).
      - ``optimizer``: if provided, use this optimizer instead of creating
        a new Adam optimizer internally.  This allows callers to set up
        parameter groups with different learning rates (e.g. slower lr
        for arrangement parameters).  Backward-compatible: if None,
        an Adam optimizer with the given ``lr`` is created as before.

    Args:
        model: SinkhornVAE instance.
        dataloader: Training data loader yielding (x,) or (x, ...) batches.
        device: Torch device.
        num_epochs: Number of training epochs.
        lr: Learning rate for Adam.
        beta: KL divergence weight.
        lam: Constant entropy regularization weight (used when
            lam_schedule is None).
        tau_init: Initial Sinkhorn temperature.
        tau_min: Minimum temperature.
        tau_decay: Exponential decay factor per epoch.
        use_gumbel: Whether to use Gumbel noise in Sinkhorn (v1.1).
        lam_schedule: Lambda schedule type ('tau_linear' or None).
        lam_max: Maximum lambda for schedule.
        optimizer: Optional pre-configured optimizer.  When None (default),
            an Adam optimizer with learning rate ``lr`` is created for all
            model parameters.

    Returns:
        history: List of dicts with per-epoch average losses.
    """
    if optimizer is None:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    tau = tau_init
    history = []

    for epoch in range(num_epochs):
        model.train()
        epoch_losses: Dict[str, float] = {}

        # --- compute current lambda ---
        if lam_schedule == "tau_linear":
            assert lam_max is not None, (
                "lam_max must be provided when lam_schedule='tau_linear'"
            )
            # Eq. 6.4: lam_t = lam_max * (1 - (tau_t - tau_min) / (tau_0 - tau_min))
            tau_range = tau_init - tau_min
            if tau_range > 0:
                current_lam = lam_max * (1.0 - (tau - tau_min) / tau_range)
            else:
                current_lam = lam_max
        else:
            current_lam = lam

        for batch in dataloader:
            x = batch[0].to(device)

            # v1.1: use_gumbel is caller-controlled, no epoch gate
            I, I_hat, mu, log_var, P = model(
                x, tau=tau, use_gumbel=use_gumbel
            )

            loss, loss_dict = compute_loss(
                I, I_hat, mu, log_var, P, model.recon_mask,
                beta=beta, lam=current_lam,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0) + v

        # Temperature annealing (Eq. 7.1)
        tau = max(tau_min, tau * tau_decay)

        n_batches = len(dataloader)
        avg = {k: v / n_batches for k, v in epoch_losses.items()}
        history.append(avg)

        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                P_log = model.sinkhorn(
                    model.compute_affinity(), tau=tau,
                    num_iters=model.num_sinkhorn_iters,
                )
                sparsity = P_log.max(dim=1).values.mean().item()
            print(
                f"  [Sinkhorn] Epoch {epoch + 1}/{num_epochs} | "
                f"tau={tau:.4f} | lam={current_lam:.4f} | "
                f"recon={avg['recon']:.4f} | kl={avg['kl']:.4f} | "
                f"perm_reg={avg['perm_reg']:.4f} | sparsity={sparsity:.4f}"
            )

    model.harden_permutation()
    print("  [Sinkhorn] Training complete. Permutation hardened.")
    return history


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(
    model: SinkhornVAE,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate the model on a dataset.

    v1.1 fixes:
      - MSE and MAE are computed using ``recon_mask`` (consistent with
        training loss), not over the full image including padding.
      - Returns per-gene R^2.

    Args:
        model: Trained SinkhornVAE.
        dataloader: Evaluation data loader.
        device: Torch device.

    Returns:
        Dictionary with:
          - 'mse': masked MSE per sample
          - 'mae': masked MAE per sample
          - 'perm_sparsity': mean max of P rows (1.0 = hard permutation)
          - 'perm_row_entropy': mean row entropy of P
          - 'per_gene_r2': [N] tensor of per-gene R^2 values
    """
    model.eval()

    mask = model.recon_mask  # [1, 1, H, W]
    num_valid = mask.sum().item()  # = N (number of valid pixels)

    mse_sum = 0.0
    mae_sum = 0.0
    n_samples = 0

    # Accumulators for per-gene R^2
    # We work in the flattened feature space: extract valid pixels
    # in row-major order -> gene dimension.
    # mask_flat: boolean [H*W]
    mask_flat = mask.reshape(-1).bool()  # [H*W]

    sum_y = None        # sum of I values per gene  [N]
    sum_y2 = None       # sum of I^2 per gene       [N]
    sum_res2 = None     # sum of (I - I_hat)^2      [N]

    with torch.no_grad():
        # Permutation statistics (computed once)
        M = model.compute_affinity()
        P = model.sinkhorn(M, tau=0.1, num_iters=50, use_gumbel=False)
        perm_sparsity = P.max(dim=1).values.mean().item()
        row_entropy = -(P * torch.log(P + EPSILON)).sum(dim=1).mean().item()

        for batch in dataloader:
            x = batch[0].to(device)
            B = x.shape[0]
            I, I_hat, _, _, _ = model(x, tau=0.1, use_gumbel=False)

            # --- masked MSE / MAE ---
            diff = I_hat - I  # [B, 1, H, W]
            mse_sum += ((diff ** 2) * mask).sum().item()
            mae_sum += (diff.abs() * mask).sum().item()
            n_samples += B

            # --- per-gene accumulators ---
            # Flatten spatial dims and select valid pixels
            I_flat = I.reshape(B, -1)[:, mask_flat]        # [B, N]
            I_hat_flat = I_hat.reshape(B, -1)[:, mask_flat]  # [B, N]

            if sum_y is None:
                N = I_flat.shape[1]
                sum_y = torch.zeros(N, device=device)
                sum_y2 = torch.zeros(N, device=device)
                sum_res2 = torch.zeros(N, device=device)

            sum_y += I_flat.sum(dim=0)
            sum_y2 += (I_flat ** 2).sum(dim=0)
            sum_res2 += ((I_flat - I_hat_flat) ** 2).sum(dim=0)

    # Per-gene R^2 = 1 - SS_res / SS_tot
    if sum_y is None or sum_y2 is None or sum_res2 is None:
        raise RuntimeError("Dataloader yielded no batches; cannot compute metrics.")
    n = float(n_samples)
    mean_y = sum_y / n
    ss_tot = sum_y2 - n * mean_y ** 2  # [N]
    ss_res = sum_res2  # [N]
    # Guard against zero variance genes
    per_gene_r2 = torch.where(
        ss_tot > EPSILON,
        1.0 - ss_res / ss_tot,
        torch.zeros_like(ss_tot),
    )

    return {
        "mse": mse_sum / (n_samples * num_valid),
        "mae": mae_sum / (n_samples * num_valid),
        "perm_sparsity": perm_sparsity,
        "perm_row_entropy": row_entropy,
        "per_gene_r2": per_gene_r2,
    }
