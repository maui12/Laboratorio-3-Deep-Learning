"""CAAE: autoencoder convolucional con regularizacion adversarial."""

from __future__ import annotations

from collections.abc import Iterator
from itertools import chain

import torch.nn as nn

from src.models.cae import CAE


class CAAE(CAE):
    """
    El mismo autoencoder del CAE mas un discriminador de codigos.

    El discriminador recibe un vector de d valores y entrega un puntaje: alto si
    cree que salio de una normal estandar, bajo si cree que lo produjo el
    encoder. Solo participa al entrenar; para reconocer no se usa, y tampoco
    sabe nada de identidades.
    """

    def __init__(self, latent_dim: int) -> None:
        super().__init__(latent_dim)
        self.discriminator = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
        )

    def encoder_parameters(self) -> Iterator[nn.Parameter]:
        return chain(self.features.parameters(), self.to_code.parameters())
