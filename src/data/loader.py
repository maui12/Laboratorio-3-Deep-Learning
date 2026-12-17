"""Descarga y carga de Olivetti y LFW en un formato comun."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.datasets import fetch_lfw_people, fetch_olivetti_faces

from src.config import (
    DATASET_DIR,
    DATASETS,
    IMAGE_SIZE,
    LFW,
    LFW_CROP,
    LFW_MIN_FACES,
    LFW_RESIZE,
    OLIVETTI,
)


@dataclass(frozen=True)
class FaceData:
    """
    Una base de rostros completa, sin separar.

    Atributos:
        name: 'olivetti' o 'lfw'.
        images: (N, 1, 64, 64) float32 en [0, 1]. El 1 es el canal gris.
        labels: (N,) int64, identidades 0 .. C-1.
        identity_names: nombre legible de cada identidad, en orden de ID.
    """

    name: str
    images: np.ndarray
    labels: np.ndarray
    identity_names: tuple[str, ...]

    def __post_init__(self) -> None:
        expected = (len(self.labels), 1, IMAGE_SIZE, IMAGE_SIZE)
        if self.images.shape != expected:
            raise ValueError(f"Forma {self.images.shape}; se esperaba {expected}.")
        # El decoder termina en sigmoide: solo puede reconstruir valores en [0, 1].
        if self.images.min() < 0.0 or self.images.max() > 1.0:
            raise ValueError("Los pixeles deben estar en [0, 1].")
        if not np.array_equal(np.unique(self.labels), np.arange(self.num_classes)):
            raise ValueError("Las etiquetas deben ser consecutivas: 0 .. C-1.")

    @property
    def num_classes(self) -> int:
        return len(self.identity_names)


def load_faces(name: str, data_home: Path = DATASET_DIR) -> FaceData:
    """Carga una base. La primera vez la descarga; luego la lee del disco."""

    if name == OLIVETTI:
        raw = fetch_olivetti_faces(data_home=str(data_home), shuffle=False)
        identity_names = tuple(f"Persona {i:02d}" for i in np.unique(raw.target))
    elif name == LFW:
        # scikit-learn ya promedia a gris y divide por 255: no repetirlo aqui.
        raw = fetch_lfw_people(
            data_home=str(data_home),
            min_faces_per_person=LFW_MIN_FACES,
            slice_=LFW_CROP,
            resize=LFW_RESIZE,
            color=False,
        )
        identity_names = tuple(str(n) for n in raw.target_names)
    else:
        raise ValueError(f"Base desconocida: {name}. Use una de {DATASETS}.")

    return FaceData(
        name=name,
        images=np.asarray(raw.images, dtype=np.float32)[:, None, :, :],
        labels=np.asarray(raw.target, dtype=np.int64),
        identity_names=identity_names,
    )
