"""Metricas de evaluacion."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.models.blocks import FaceAutoencoder


@torch.no_grad()
def reconstruction_mse(
    model: FaceAutoencoder, loader: DataLoader, device: torch.device
) -> float:
    """
    Error cuadratico medio por pixel sobre todas las fotos del loader.

    Es la misma medida para CAE, CVAE y CAAE, aunque entrenen con perdidas
    distintas. Suma por lote y divide al final: el ultimo lote suele ser mas
    chico y promediar promedios le daria demasiado peso.
    """

    model.eval()
    total, pixels = 0.0, 0
    for images, _ in loader:
        images = images.to(device)
        total += F.mse_loss(model(images), images, reduction="sum").item()
        pixels += images.numel()
    return total / pixels


@torch.no_grad()
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Puntajes por persona [N, C] y etiquetas reales [N], en orden."""

    model.eval()
    outputs = [(model(codes.to(device)).cpu(), labels) for codes, labels in loader]
    logits, labels = zip(*outputs)
    return torch.cat(logits), torch.cat(labels)


def macro_f1(labels: torch.Tensor, predicted: torch.Tensor, num_classes: int) -> float:
    """
    Promedio del F1 de cada persona.

    El F1 de una persona es 2 * aciertos / (fotos suyas + veces que se la
    predijo): baja si no se la reconoce y tambien si se la confunde con otros.
    """

    hits = torch.bincount(labels[labels == predicted], minlength=num_classes)
    real = torch.bincount(labels, minlength=num_classes)
    guessed = torch.bincount(predicted, minlength=num_classes)
    return (2 * hits / (real + guessed).clamp_min(1)).mean().item()


def classification_metrics(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, float]:
    """
    Perdida, accuracy y macro-F1 sobre todo el loader.

    Accuracy es la fraccion de fotos acertadas. En macro-F1 todas las personas
    pesan igual, aunque algunas tengan muchas mas fotos (como en LFW). Por eso
    es la medida que elige los modelos.
    """

    logits, labels = predict(model, loader, device)
    predicted = logits.argmax(dim=1)
    return {
        "loss": F.cross_entropy(logits, labels).item(),
        "accuracy": (predicted == labels).float().mean().item(),
        "macro_f1": macro_f1(labels, predicted, logits.shape[1]),
    }
