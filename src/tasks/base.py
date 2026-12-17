"""Interfaz comun para entrenar cualquiera de los autoencoders."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
from torch.utils.data import DataLoader

from src.config import AutoencoderConfig
from src.evaluation.metrics import reconstruction_mse
from src.models.blocks import FaceAutoencoder


class AutoencoderTask(ABC):
    """
    Define como aprende un modelo con un lote de fotos.

    Cada tarea crea sus propios optimizadores, porque no todos los modelos se
    actualizan igual: el CAE da un paso por lote y el CAAE necesita tres. Asi el
    Trainer sirve para todos sin conocer esas diferencias.
    """

    def __init__(self, model: FaceAutoencoder, config: AutoencoderConfig) -> None:
        self.model = model
        self.config = config

    @abstractmethod
    def training_step(self, images: torch.Tensor) -> dict[str, float]:
        """Actualiza los pesos con un lote y devuelve sus perdidas promedio."""

    def validate(self, loader: DataLoader, device: torch.device) -> dict[str, float]:
        """
        Medidas en VAL. "mse" siempre esta: con ella se elige la mejor epoca.

        Cada tarea puede agregar las suyas, solo para vigilar el entrenamiento.
        """

        return {"mse": reconstruction_mse(self.model, loader, device)}
