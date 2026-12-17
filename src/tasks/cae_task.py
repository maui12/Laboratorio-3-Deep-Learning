"""Entrenamiento del CAE: minimizar el error de reconstruccion."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.config import AutoencoderConfig
from src.models.blocks import FaceAutoencoder
from src.tasks.base import AutoencoderTask


class CAETask(AutoencoderTask):
    """El objetivo es la propia foto: las identidades no intervienen."""

    def __init__(self, model: FaceAutoencoder, config: AutoencoderConfig) -> None:
        super().__init__(model, config)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    def training_step(self, images: torch.Tensor) -> dict[str, float]:
        self.optimizer.zero_grad()  # borra los gradientes del lote anterior
        loss = F.mse_loss(self.model(images), images)
        loss.backward()  # calcula cuanto influyo cada peso en el error
        self.optimizer.step()  # ajusta los pesos para reducirlo
        return {"mse": loss.item()}
