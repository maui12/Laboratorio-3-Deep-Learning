"""Entrenamiento del CVAE: reconstruir y mantener ordenados los codigos."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from src.config import CVAEConfig
from src.models.cvae import CVAE
from src.tasks.base import AutoencoderTask


def kl_divergence(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    Distancia de cada codigo a una normal de media 0 y varianza 1 [B].

    Vale 0 si ya es esa normal y crece mientras mas se aleja. Se suma sobre las
    d coordenadas.
    """

    return -0.5 * (1 + logvar - mean.square() - logvar.exp()).sum(dim=1)


class CVAETask(AutoencoderTask):
    """
    Perdida por foto = error de reconstruccion + beta * KL.

    Las dos partes compiten: la primera quiere codigos muy distintos entre si
    para reconstruir bien; la segunda los quiere juntos y parecidos a una
    normal. Beta decide cuanto pesa la segunda.
    """

    model: CVAE
    config: CVAEConfig

    def __init__(self, model: CVAE, config: CVAEConfig) -> None:
        super().__init__(model, config)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    def training_step(self, images: torch.Tensor) -> dict[str, float]:
        self.optimizer.zero_grad()
        mean, logvar = self.model.distribution(images)
        rebuilt = self.model.decoder(self.model.sample(mean, logvar))

        # Se suma por pixeles y por coordenadas, y se promedia entre las fotos.
        squared_error = (rebuilt - images).square().flatten(1).sum(dim=1)
        kl = kl_divergence(mean, logvar)
        loss = (squared_error + self.config.beta * kl).mean()
        loss.backward()
        self.optimizer.step()
        return {
            "loss": loss.item(),
            # Promedio por pixel, para poder compararlo con CAE y CAAE.
            "mse": squared_error.mean().item() / images[0].numel(),
            "kl": kl.mean().item(),
        }

    @torch.no_grad()
    def validate(self, loader: DataLoader, device: torch.device) -> dict[str, float]:
        metrics = super().validate(loader, device)
        total = 0.0
        for images, _ in loader:
            total += kl_divergence(*self.model.distribution(images.to(device))).sum()
        return {**metrics, "kl": float(total) / len(loader.dataset)}
