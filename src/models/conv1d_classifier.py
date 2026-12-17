"""CNN 1D propia: predice la identidad a partir del codigo z."""

from __future__ import annotations

import torch
import torch.nn as nn


class Conv1dClassifier(nn.Module):
    """
    Codigo [B, 1, d] -> un puntaje por persona [B, C].

    Decisiones de diseno:
        - Dos convoluciones: hay pocas fotos por persona, y una red mas
          profunda memorizaria con mas facilidad.
        - padding = kernel // 2 y sin pooling: la longitud d no cambia, asi no
          se pierde ninguna coordenada del codigo, que ya viene comprimido.
        - Flatten en vez de promediar a lo largo de z: cada coordenada tiene un
          significado propio, y el promedio borraria cual fue la que se activo.
        - Dropout antes de la capa final, que concentra casi todos los pesos.
    """

    def __init__(
        self,
        latent_dim: int,
        num_classes: int,
        channels: int,
        kernel: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if kernel % 2 == 0:
            raise ValueError("kernel debe ser impar para conservar la longitud de z.")
        padding = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(1, channels, kernel, padding=padding),  # ch x d
            nn.ReLU(),
            nn.Conv1d(channels, 2 * channels, kernel, padding=padding),  # 2ch x d
            nn.ReLU(),
            nn.Flatten(),  # 2ch * d
            nn.Dropout(dropout),
            nn.Linear(2 * channels * latent_dim, num_classes),
        )

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        return self.net(codes)
