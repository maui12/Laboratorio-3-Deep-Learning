"""CAE: autoencoder convolucional."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.blocks import (
    NUM_FEATURES,
    FaceAutoencoder,
    conv_decoder,
    conv_features,
)


class CAE(FaceAutoencoder):
    """
    Comprime la foto en d valores y la reconstruye desde ellos.

    Como 4096 pixeles deben pasar por solo 32 o 64 valores (cuello de botella),
    la red se ve obligada a conservar lo que mejor resume la cara.
    """

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.features = conv_features()
        self.to_code = nn.Linear(NUM_FEATURES, latent_dim)
        self.decoder = conv_decoder(latent_dim)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.to_code(self.features(images))
