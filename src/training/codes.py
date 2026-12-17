"""Convierte fotos en codigos z normalizados, con el encoder congelado."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.blocks import FaceAutoencoder


@torch.no_grad()
def extract_codes(
    model: FaceAutoencoder, loader: DataLoader, device: torch.device
) -> torch.Tensor:
    """
    Fotos del loader -> codigos [N, d], en el mismo orden.

    El loader no debe mezclar (shuffle=False): el codigo i tiene que seguir
    correspondiendo a la etiqueta i. no_grad impide que el encoder aprenda.
    """

    model.eval()
    return torch.cat([model.encode(images.to(device)).cpu() for images, _ in loader])


@dataclass(frozen=True)
class CodeNormalizer:
    """
    Deja cada coordenada de z con media 0 y desviacion 1.

    Media y desviacion se calculan SOLO con TRAIN y se reutilizan igual en
    VAL, TEST y la app: calcularlas con esas fotos filtraria informacion.
    """

    mean: torch.Tensor  # [1, d]
    std: torch.Tensor  # [1, d]

    @classmethod
    def fit(cls, train_codes: torch.Tensor) -> CodeNormalizer:
        std = train_codes.std(dim=0, unbiased=False, keepdim=True)
        return cls(
            mean=train_codes.mean(dim=0, keepdim=True),
            std=std.clamp_min(1e-6),  # evita dividir por cero
        )

    def __call__(self, codes: torch.Tensor) -> torch.Tensor:
        """Codigos [N, d] -> entrada del clasificador [N, 1, d]."""

        return ((codes - self.mean) / self.std).unsqueeze(1)


@dataclass(frozen=True)
class CodeSet:
    """
    Codigos normalizados de TRAIN y VAL, listos para cualquier clasificador.

    CNN 1D y FCN reciben exactamente este mismo objeto, asi la comparacion
    entre ellas es justa. No incluye TEST a proposito.
    """

    train_inputs: torch.Tensor  # [N, 1, d]
    train_labels: np.ndarray
    val_inputs: torch.Tensor
    val_labels: np.ndarray
    normalizer: CodeNormalizer
    num_classes: int

    @property
    def latent_dim(self) -> int:
        return self.train_inputs.shape[-1]
