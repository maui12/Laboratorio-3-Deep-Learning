"""Crea, guarda y carga autoencoders y clasificadores por nombre."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn

from src.config import ClassifierConfig
from src.models.blocks import FaceAutoencoder
from src.models.caae import CAAE
from src.models.cae import CAE
from src.models.conv1d_classifier import Conv1dClassifier
from src.models.cvae import CVAE

AUTOENCODERS: dict[str, type[FaceAutoencoder]] = {
    "cae": CAE,
    "cvae": CVAE,
    "caae": CAAE,
}


def build_autoencoder(name: str, latent_dim: int) -> FaceAutoencoder:
    if name not in AUTOENCODERS:
        raise ValueError(f"Autoencoder desconocido: {name}. Use {list(AUTOENCODERS)}.")
    return AUTOENCODERS[name](latent_dim)


def save_autoencoder(
    model: FaceAutoencoder, name: str, latent_dim: int, path: Path
) -> None:
    """Guarda los pesos junto con lo necesario para reconstruir la red."""

    torch.save(
        {"name": name, "latent_dim": latent_dim, "weights": model.state_dict()}, path
    )


def load_autoencoder(path: Path) -> FaceAutoencoder:
    """Carga un autoencoder congelado, listo para extraer codigos."""

    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_autoencoder(saved["name"], saved["latent_dim"])
    model.load_state_dict(saved["weights"])
    return model.eval().requires_grad_(False)


def _build_cnn1d(
    latent_dim: int, num_classes: int, config: ClassifierConfig
) -> nn.Module:
    return Conv1dClassifier(
        latent_dim, num_classes, config.channels, config.kernel, config.dropout
    )


def _build_fcn(
    latent_dim: int, num_classes: int, config: ClassifierConfig
) -> nn.Module:
    # Se importa aqui porque tsai tarda varios segundos en cargar y el resto
    # de los comandos no lo necesita.
    from src.models.fcn import build_fcn

    return build_fcn(num_classes, config.channels)


CLASSIFIER_BUILDERS: dict[str, Callable[[int, int, ClassifierConfig], nn.Module]] = {
    "cnn1d": _build_cnn1d,
    "fcn": _build_fcn,
}


def build_classifier(
    name: str, latent_dim: int, num_classes: int, config: ClassifierConfig
) -> nn.Module:
    if name not in CLASSIFIER_BUILDERS:
        raise ValueError(
            f"Clasificador desconocido: {name}. Use {list(CLASSIFIER_BUILDERS)}."
        )
    return CLASSIFIER_BUILDERS[name](latent_dim, num_classes, config)


def save_classifier(
    model: nn.Module,
    name: str,
    latent_dim: int,
    num_classes: int,
    config: ClassifierConfig,
    mean: torch.Tensor,
    std: torch.Tensor,
    path: Path,
) -> None:
    """
    Guarda el clasificador junto con la media y desviacion de sus codigos.

    Van en el mismo archivo porque sin esa normalizacion exacta el clasificador
    recibiria valores en otra escala y fallaria sin avisar.
    """

    torch.save(
        {
            "name": name,
            "latent_dim": latent_dim,
            "num_classes": num_classes,
            "config": asdict(config),
            "mean": mean,
            "std": std,
            "weights": model.state_dict(),
        },
        path,
    )


def load_classifier(path: Path) -> tuple[nn.Module, torch.Tensor, torch.Tensor]:
    """Devuelve (clasificador listo para predecir, media, desviacion)."""

    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = build_classifier(
        saved["name"],
        saved["latent_dim"],
        saved["num_classes"],
        ClassifierConfig(**saved["config"]),
    )
    model.load_state_dict(saved["weights"])
    return model.eval().requires_grad_(False), saved["mean"], saved["std"]
