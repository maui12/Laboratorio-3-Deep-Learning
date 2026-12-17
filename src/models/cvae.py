"""CVAE: autoencoder variacional convolucional."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.blocks import (
    NUM_FEATURES,
    FaceAutoencoder,
    conv_decoder,
    conv_features,
)


class CVAE(FaceAutoencoder):
    """
    Describe cada foto con una distribucion normal en vez de un punto fijo.

    El encoder entrega dos vectores de d valores: la media (donde esta la cara
    en el espacio de codigos) y el logaritmo de la varianza (cuanta
    incertidumbre hay en cada coordenada). Se usa el logaritmo porque puede ser
    cualquier numero, mientras que una varianza no puede ser negativa.
    """

    def __init__(self, latent_dim: int) -> None:
        super().__init__()
        self.features = conv_features()
        self.to_mean = nn.Linear(NUM_FEATURES, latent_dim)
        self.to_logvar = nn.Linear(NUM_FEATURES, latent_dim)
        self.decoder = conv_decoder(latent_dim)

    def distribution(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Fotos -> (media, log-varianza), ambas [B, d]."""

        features = self.features(images)
        return self.to_mean(features), self.to_logvar(features)

    @staticmethod
    def sample(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparametrizacion: z = media + desviacion * ruido.

        El azar queda solo en el ruido, asi los gradientes pueden llegar a la
        media y a la varianza, que son las que deben aprender.
        """

        return mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Codigo para reconocer: la media, que no depende del azar."""

        return self.distribution(images)[0]
