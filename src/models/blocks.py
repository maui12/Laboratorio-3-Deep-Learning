"""Piezas convolucionales que comparten CAE, CVAE y CAAE."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

# Salida de la ultima convolucion: 64 canales de 8 x 8 = 4096 valores.
FEATURE_SHAPE = (64, 8, 8)
NUM_FEATURES = 64 * 8 * 8


def conv_features() -> nn.Sequential:
    """
    Foto [B, 1, 64, 64] -> caracteristicas [B, 4096].

    Cada convolucion con stride 2 reduce a la mitad alto y ancho, mientras
    aumentan los canales: menos detalle espacial, mas patrones distintos.
    """

    return nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),  # 16 x 32 x 32
        nn.ReLU(),
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 32 x 16 x 16
        nn.ReLU(),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 64 x 8 x 8
        nn.ReLU(),
        nn.Flatten(),
    )


def conv_decoder(latent_dim: int) -> nn.Sequential:
    """
    Codigo [B, d] -> foto reconstruida [B, 1, 64, 64].

    Recorre el camino inverso: cada convolucion transpuesta duplica alto y
    ancho. La sigmoide final deja los pixeles en [0, 1], como las fotos.
    """

    return nn.Sequential(
        nn.Linear(latent_dim, NUM_FEATURES),
        nn.ReLU(),
        nn.Unflatten(1, FEATURE_SHAPE),
        nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 16 x 16
        nn.ReLU(),
        nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # 32 x 32
        nn.ReLU(),
        nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),  # 64 x 64
        nn.Sigmoid(),
    )


class FaceAutoencoder(nn.Module, ABC):
    """
    Lo que todo autoencoder del laboratorio debe ofrecer.

    El resto del proyecto (validacion, extraccion de codigos, app) solo usa
    encode() y forward(), sin importar cual de los tres modelos sea.
    """

    decoder: nn.Module

    @abstractmethod
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Fotos [B, 1, 64, 64] -> codigo determinista [B, d]."""

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Reconstruye las fotos a partir de su codigo."""

        return self.decoder(self.encode(images))
