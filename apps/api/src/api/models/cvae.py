"""Conditional variational autoencoder for topology generation."""

import torch
from torch import nn


class ConditionalVAE(nn.Module):
    """Conditional VAE for generating 60 x 60 topology density fields."""

    def __init__(self, latent_dim: int = 32, cond_dim: int = 32) -> None:
        """Initialize the encoder, decoder, and condition network."""
        super().__init__()
        self.latent_dim = latent_dim
        self.cond_net = nn.Sequential(
            nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, cond_dim), nn.SiLU()
        )
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.SiLU(),  # 60 -> 30
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.SiLU(),  # 30 -> 15
            nn.Conv2d(64, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.SiLU(),  # 15 -> 8
            nn.Conv2d(128, 128, 3, 2, 1),
            nn.BatchNorm2d(128),
            nn.SiLU(),  # 8 -> 4
            nn.Flatten(),
        )
        self.mu = nn.Linear(128 * 4 * 4 + cond_dim, latent_dim)
        self.logvar = nn.Linear(128 * 4 * 4 + cond_dim, latent_dim)
        self.fc_dec = nn.Sequential(
            nn.Linear(latent_dim + cond_dim, 128 * 4 * 4), nn.SiLU()
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.SiLU(),  # 4 -> 8
            nn.ConvTranspose2d(128, 64, 3, 2, 1),
            nn.BatchNorm2d(64),
            nn.SiLU(),  # 8 -> 15
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.SiLU(),  # 15 -> 30
            nn.ConvTranspose2d(32, 1, 4, 2, 1),  # 30 -> 60, logits
        )

    def encode(
        self, x: torch.Tensor, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode densities and conditions into latent parameters."""
        h = torch.cat((self.encoder(x), self.cond_net(c)), dim=1)
        return self.mu(h), self.logvar(h)

    def decode_logits(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """Decode latent vectors and conditions into density logits."""
        h = self.fc_dec(torch.cat((z, self.cond_net(c)), dim=1)).reshape(
            -1, 128, 4, 4
        )
        logits: torch.Tensor = self.decoder(h)
        return logits

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        sample: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Perform a CVAE forward pass."""
        mu, logvar = self.encode(x, c)
        z = (
            mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
            if sample
            else mu
        )
        return self.decode_logits(z, c), mu, logvar

    @torch.no_grad()
    def generate(
        self,
        conditions: torch.Tensor,
        threshold: float = 0.5,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate topology density fields from conditions."""
        self.eval()
        z = torch.randn(
            conditions.shape[0], self.latent_dim, device=conditions.device
        )
        prob = torch.sigmoid(self.decode_logits(z, conditions))
        return prob, (prob >= threshold).float()
