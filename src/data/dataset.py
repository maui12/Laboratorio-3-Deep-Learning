"""Entrega fotos o codigos a PyTorch en lotes."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.loader import FaceData


def make_tensor_loader(
    inputs: torch.Tensor,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
    seed: int = 0,
) -> DataLoader:
    """
    Crea un DataLoader de pares (entrada, etiqueta).

    Usar shuffle=True solo en TRAIN; la semilla hace repetible ese orden.
    """

    return DataLoader(
        TensorDataset(inputs, torch.from_numpy(labels)),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
    )


def make_loader(
    data: FaceData,
    indices: np.ndarray,
    batch_size: int,
    shuffle: bool = False,
    seed: int = 0,
) -> DataLoader:
    """
    Crea un DataLoader con las fotos de una particion.

    Cada lote es (imagenes [B, 1, 64, 64] float32, etiquetas [B] int64).
    """

    images = torch.from_numpy(data.images[indices])
    return make_tensor_loader(images, data.labels[indices], batch_size, shuffle, seed)
