"""Reconocer una foto con los modelos finales, sin entrenar nada."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch

from src.config import CLASSIFIERS, DATASETS, ENCODERS, RESULTS_DIR
from src.experiment import autoencoder_dir
from src.models import load_autoencoder, load_classifier
from src.pipeline import final_dir
from src.training import CodeNormalizer


@dataclass(frozen=True)
class ModelKey:
    """Identifica un modelo final ya entrenado."""

    dataset: str
    encoder: str
    latent_dim: int
    classifier: str
    seed: int


@dataclass(frozen=True)
class Recognition:
    """
    Atributos:
        reconstruction: foto que el decoder rehace desde el codigo [64, 64].
        candidates: personas mas probables, como (etiqueta, probabilidad).
    """

    reconstruction: np.ndarray
    candidates: list[tuple[int, float]]


def available_models() -> list[ModelKey]:
    """Modelos finales completos que hay en results/final/."""

    keys = []
    for dataset in DATASETS:
        for path in sorted((RESULTS_DIR / "final" / dataset).glob("*/s*/metrics.json")):
            metrics = json.loads(path.read_text("utf-8"))
            fields = ("encoder", "latent_dim", "classifier", "seed")
            key = ModelKey(dataset, *(metrics[field] for field in fields))
            folder = autoencoder_dir(key.dataset, key.encoder, key.latent_dim, key.seed)
            if (folder / "model.pt").exists():
                keys.append(key)
    return sorted(
        keys,
        key=lambda k: (
            DATASETS.index(k.dataset),
            ENCODERS.index(k.encoder),
            CLASSIFIERS.index(k.classifier),
            k.latent_dim,
            k.seed,
        ),
    )


class Recognizer:
    """Encoder, normalizacion y clasificador de un mismo modelo final."""

    def __init__(self, key: ModelKey) -> None:
        folder = autoencoder_dir(key.dataset, key.encoder, key.latent_dim, key.seed)
        self.autoencoder = load_autoencoder(folder / "model.pt")
        self.classifier, mean, std = load_classifier(
            final_dir(
                key.dataset, key.encoder, key.latent_dim, key.classifier, key.seed
            )
            / "model.pt"
        )
        self.normalize = CodeNormalizer(mean, std)

    @torch.no_grad()
    def recognize(self, photo: np.ndarray, top: int = 3) -> Recognition:
        """Foto [1, 64, 64] en [0, 1] -> codigo z -> personas mas probables."""

        codes = self.autoencoder.encode(torch.from_numpy(photo[None]))
        rebuilt = self.autoencoder.decoder(codes)
        probabilities = self.classifier(self.normalize(codes)).softmax(dim=1)[0]
        values, labels = probabilities.topk(top)
        return Recognition(
            reconstruction=rebuilt[0, 0].numpy(),
            candidates=list(zip(labels.tolist(), values.tolist())),
        )
