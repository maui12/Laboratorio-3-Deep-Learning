"""Ciclo de entrenamiento con parada temprana."""

from __future__ import annotations

import copy
import math
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import ClassifierConfig
from src.data import make_tensor_loader
from src.evaluation.metrics import classification_metrics
from src.models import build_classifier
from src.tasks.base import AutoencoderTask
from src.tasks.classification_task import ClassificationTask
from src.training.codes import CodeSet
from src.utils import set_seed

# Recibe (epoca, medida de VAL) y responde si hay que cortar el entrenamiento.
EpochCallback = Callable[[int, float], bool]


@dataclass(frozen=True)
class TrainingResult:
    """
    Atributos:
        history: una fila por epoca, con las perdidas de TRAIN y lo medido en VAL.
        best_epoch, best_value: epoca cuyos pesos se conservaron y su resultado
            en VAL (MSE para un autoencoder, macro-F1 para un clasificador).
        seconds: duracion total, incluida la validacion.
        stopped: True si lo corto el callback (una prueba podada por Optuna).
    """

    history: list[dict[str, float]]
    best_epoch: int
    best_value: float
    seconds: float
    stopped: bool = False


def _fit(
    model: nn.Module,
    step: Callable[[torch.Tensor, torch.Tensor], dict[str, float]],
    validate: Callable[[], dict[str, float]],
    monitor: str,
    maximize: bool,
    train_loader: DataLoader,
    max_epochs: int,
    patience: int,
    device: torch.device,
    on_epoch: EpochCallback | None = None,
) -> TrainingResult:
    """
    Ciclo comun a todos los modelos.

    Entrena con TRAIN y usa la medida `monitor` de VAL para decidir cuando
    parar. Al terminar, el modelo queda con los pesos de la MEJOR epoca de VAL,
    no con los de la ultima.
    """

    sign = 1.0 if maximize else -1.0
    history: list[dict[str, float]] = []
    best_score, best_epoch, best_weights = float("-inf"), 0, None
    stopped = False
    start = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        totals: dict[str, float] = defaultdict(float)
        for inputs, labels in train_loader:
            for name, value in step(inputs.to(device), labels.to(device)).items():
                if not math.isfinite(value):
                    raise RuntimeError(f"'{name}' no es finito en la epoca {epoch}.")
                totals[name] += value * len(inputs)

        num_samples = len(train_loader.dataset)
        row = {f"train_{name}": value / num_samples for name, value in totals.items()}
        row.update({f"val_{name}": value for name, value in validate().items()})
        history.append({"epoch": epoch, **row})

        score = sign * row[f"val_{monitor}"]
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_weights = copy.deepcopy(model.state_dict())

        stopped = on_epoch is not None and on_epoch(epoch, row[f"val_{monitor}"])
        if stopped or epoch - best_epoch >= patience:
            break

    if best_weights is None:
        raise RuntimeError(f"'{monitor}' de VAL nunca fue valido: revisar si hay NaN.")
    model.load_state_dict(best_weights)
    model.eval()
    return TrainingResult(
        history, best_epoch, sign * best_score, time.perf_counter() - start, stopped
    )


def train_autoencoder(
    task: AutoencoderTask,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
) -> TrainingResult:
    """Entrena con fotos y conserva la epoca con menor MSE en VAL."""

    return _fit(
        task.model,
        step=lambda images, _: task.training_step(images),  # ignora identidades
        validate=lambda: task.validate(val_loader, device),
        monitor="mse",
        maximize=False,
        train_loader=train_loader,
        max_epochs=task.config.max_epochs,
        patience=task.config.patience,
        device=device,
    )


def train_classifier(
    task: ClassificationTask,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    on_epoch: EpochCallback | None = None,
) -> TrainingResult:
    """Entrena con codigos y conserva la epoca con mayor macro-F1 en VAL."""

    return _fit(
        task.model,
        step=task.training_step,
        validate=lambda: classification_metrics(task.model, val_loader, device),
        monitor="macro_f1",
        maximize=True,
        train_loader=train_loader,
        max_epochs=task.config.max_epochs,
        patience=task.config.patience,
        device=device,
        on_epoch=on_epoch,
    )


def fit_classifier(
    name: str,
    config: ClassifierConfig,
    codes: CodeSet,
    seed: int,
    device: torch.device,
    on_epoch: EpochCallback | None = None,
) -> tuple[nn.Module, TrainingResult]:
    """Crea un clasificador desde cero y lo entrena sobre los codigos."""

    set_seed(seed)  # antes de crear la red: define sus pesos iniciales
    model = build_classifier(name, codes.latent_dim, codes.num_classes, config)
    model.to(device)
    result = train_classifier(
        ClassificationTask(model, config),
        make_tensor_loader(
            codes.train_inputs, codes.train_labels, config.batch_size, True, seed
        ),
        make_tensor_loader(codes.val_inputs, codes.val_labels, batch_size=256),
        device,
        on_epoch,
    )
    return model, result
