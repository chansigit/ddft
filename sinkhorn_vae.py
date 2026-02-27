"""Algorithm 1: Sinkhorn-Knopp Feature Arrangement + Convolutional VAE

Learns a soft permutation of features into a 2D grid via Sinkhorn-Knopp
iterations on a learnable affinity matrix, then reconstructs through a
convolutional VAE. The reconstruction signal drives the permutation module
to discover meaningful feature topology.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def choose_grid_size(N, align_to=16):
    """Choose H, W such that H*W >= N and H ≈ W, aligned to `align_to`."""
    side = math.ceil(math.sqrt(N))
    if align_to > 1:
        side = math.ceil(side / align_to) * align_to
    return side, side


class Encoder(nn.Module):
    def __init__(self, H, W, latent_dim):
        super().__init__()
        num_layers = min(4, int(math.log2(min(H, W))))
        channels = [1] + [min(32 * (2 ** i), 256) for i in range(num_layers)]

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

    def forward(self, I):
        h = self.conv_layers(I).flatten(start_dim=1)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    def __init__(self, H, W, latent_dim):
        super().__init__()
        num_layers = min(4, int(math.log2(min(H, W))))
        channels = [1] + [min(32 * (2 ** i), 256) for i in range(num_layers)]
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
                    channels_dec[i], channels_dec[i + 1], 3,
                    stride=2, padding=1, output_padding=1,
                )
            )
            if i < num_layers - 1:
                layers += [nn.BatchNorm2d(channels_dec[i + 1]), nn.ReLU()]
            else:
                layers.append(nn.Sigmoid())
        self.deconv_layers = nn.Sequential(*layers)

    def forward(self, z):
        h = self.fc(z).reshape(-1, self.first_ch, self.h_out, self.w_out)
        return self.deconv_layers(h)


class SinkhornVAE(nn.Module):
    def __init__(self, N, d=64, latent_dim=32, num_sinkhorn_iters=10):
        super().__init__()
        self.N = N
        self.d = d
        self.num_sinkhorn_iters = num_sinkhorn_iters
        self.H, self.W = choose_grid_size(N)

        # Learnable feature & grid embeddings
        self.feature_embed = nn.Parameter(torch.randn(N, d) * 0.01)
        self.grid_embed = nn.Parameter(torch.randn(N, d) * 0.01)

        # Convolutional VAE
        self.encoder = Encoder(self.H, self.W, latent_dim)
        self.decoder = Decoder(self.H, self.W, latent_dim)

        # Precompute valid-pixel mask for reconstruction loss
        mask = torch.zeros(1, 1, self.H, self.W)
        for i in range(N):
            r, c = i // self.W, i % self.W
            mask[0, 0, r, c] = 1.0
        self.register_buffer('recon_mask', mask)

        print(f"SinkhornVAE: N={N}, grid={self.H}x{self.W}={self.H*self.W}, "
              f"pad={self.H*self.W - N}, d={d}, latent={latent_dim}")

    def compute_affinity(self):
        return self.feature_embed @ self.grid_embed.T / math.sqrt(self.d)

    def sinkhorn(self, M, tau, num_iters, use_gumbel=False):
        if use_gumbel and self.training:
            U = torch.rand_like(M).clamp(1e-20, 1.0)
            M = M + (-torch.log(-torch.log(U)))

        use_double = self.N > 500
        S = torch.exp((M / tau).double() if use_double else M / tau)

        for _ in range(num_iters):
            S = S / (S.sum(dim=1, keepdim=True) + 1e-12)
            S = S / (S.sum(dim=0, keepdim=True) + 1e-12)

        return S.float() if use_double else S

    def reparameterize(self, mu, log_var):
        std = torch.exp(0.5 * log_var)
        return mu + std * torch.randn_like(std)

    def forward(self, x, tau=1.0, use_gumbel=False):
        M = self.compute_affinity()
        P = self.sinkhorn(M, tau, self.num_sinkhorn_iters, use_gumbel)

        x_perm = (P.T @ x.T).T  # [B, N]
        if self.N < self.H * self.W:
            x_perm = F.pad(x_perm, (0, self.H * self.W - self.N))
        I = x_perm.reshape(-1, 1, self.H, self.W)

        mu, log_var = self.encoder(I)
        z = self.reparameterize(mu, log_var)
        I_hat = self.decoder(z)

        return I, I_hat, mu, log_var, P

    def harden_permutation(self):
        with torch.no_grad():
            M = self.compute_affinity()
            from scipy.optimize import linear_sum_assignment
            cost = -M.cpu().numpy()
            row_ind, col_ind = linear_sum_assignment(cost)
            P_hard = torch.zeros(self.N, self.N, device=self.feature_embed.device)
            P_hard[row_ind, col_ind] = 1.0
            self.register_buffer('P_hard', P_hard)
        return row_ind, col_ind

    def get_feature_order(self):
        with torch.no_grad():
            M = self.compute_affinity()
        from scipy.optimize import linear_sum_assignment
        cost = -M.cpu().numpy()
        _, col_ind = linear_sum_assignment(cost)
        return col_ind


def compute_loss(I, I_hat, mu, log_var, P, mask, beta=1.0, lam=0.01):
    # Masked reconstruction loss (only on valid feature positions)
    diff_sq = (I_hat - I) ** 2
    recon_loss = (diff_sq * mask).sum() / (mask.sum() * I.shape[0])

    # KL divergence
    kl_loss = -0.5 * torch.mean(
        torch.sum(1 + log_var - mu.pow(2) - log_var.exp(), dim=1)
    )

    # Permutation regularization (negative entropy → encourage hard assignment)
    perm_reg = -(P * torch.log(P + 1e-20)).sum() / P.shape[0]

    total_loss = recon_loss + beta * kl_loss + lam * perm_reg
    return total_loss, {
        'total': total_loss.item(),
        'recon': recon_loss.item(),
        'kl': kl_loss.item(),
        'perm_reg': perm_reg.item(),
    }


def train_sinkhorn_vae(model, dataloader, device, num_epochs=100, lr=1e-3,
                       beta=1.0, lam=0.01,
                       tau_init=1.0, tau_min=0.1, tau_decay=0.995):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    tau = tau_init
    history = []

    for epoch in range(num_epochs):
        model.train()
        epoch_losses = {}

        for batch in dataloader:
            x = batch[0].to(device)
            use_gumbel = epoch >= 50
            I, I_hat, mu, log_var, P = model(x, tau=tau, use_gumbel=use_gumbel)

            loss, loss_dict = compute_loss(
                I, I_hat, mu, log_var, P, model.recon_mask,
                beta=beta, lam=lam,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            for k, v in loss_dict.items():
                epoch_losses[k] = epoch_losses.get(k, 0) + v

        tau = max(tau_min, tau * tau_decay)
        n_batches = len(dataloader)
        avg = {k: v / n_batches for k, v in epoch_losses.items()}
        history.append(avg)

        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                sparsity = P.max(dim=1).values.mean().item()
            print(f"  [Sinkhorn] Epoch {epoch+1}/{num_epochs} | tau={tau:.4f} | "
                  f"recon={avg['recon']:.4f} | kl={avg['kl']:.4f} | "
                  f"perm_reg={avg['perm_reg']:.4f} | sparsity={sparsity:.4f}")

    model.harden_permutation()
    print("  [Sinkhorn] Training complete. Permutation hardened.")
    return history


def evaluate(model, dataloader, device):
    model.eval()
    mse_sum = mae_sum = 0.0
    with torch.no_grad():
        M = model.compute_affinity()
        P = model.sinkhorn(M, tau=0.1, num_iters=50, use_gumbel=False)
        perm_sparsity = P.max(dim=1).values.mean().item()
        row_entropy = -(P * torch.log(P + 1e-20)).sum(dim=1).mean().item()

        for batch in dataloader:
            x = batch[0].to(device)
            I, I_hat, _, _, _ = model(x, tau=0.1, use_gumbel=False)
            mse_sum += F.mse_loss(I_hat, I, reduction='sum').item()
            mae_sum += F.l1_loss(I_hat, I, reduction='sum').item()

    n = len(dataloader.dataset)
    return {
        'mse': mse_sum / n,
        'mae': mae_sum / n,
        'perm_sparsity': perm_sparsity,
        'perm_row_entropy': row_entropy,
    }
