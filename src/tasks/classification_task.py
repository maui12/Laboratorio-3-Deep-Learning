"""Entrenamiento de un clasificador: acertar la identidad desde z."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import ClassifierConfig


class ClassificationTask:
    """
    Sirve para la CNN 1D propia y para la FCN.

    Recibe codigos ya calculados, no fotos: por eso el encoder no puede
    cambiar mientras el clasificador aprende.
    """

    def __init__(self, model: nn.Module, config: ClassifierConfig) -> None:
        self.model = model
        self.config = config
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

    def training_step(
        self, codes: torch.Tensor, labels: torch.Tensor
    ) -> dict[str, float]:
        self.optimizer.zero_grad()
        # Entropia cruzada: castiga dar poca probabilidad a la persona correcta.
        loss = F.cross_entropy(self.model(codes), labels)
        loss.backward()
        self.optimizer.step()
        return {"loss": loss.item()}
