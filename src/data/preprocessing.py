"""Particiones TRAIN/VAL/TEST: se crean una vez, se guardan y se reutilizan."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.config import SPLITS_DIR, SplitConfig
from src.data.loader import FaceData


@dataclass(frozen=True)
class Split:
    """Indices de las fotos de cada particion, relativos a FaceData."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def items(self) -> tuple[tuple[str, np.ndarray], ...]:
        return (("train", self.train), ("val", self.val), ("test", self.test))

    def validate(self, labels: np.ndarray) -> None:
        """Comprueba que no haya fugas y que todas las identidades participen."""

        # Cada foto debe aparecer una sola vez entre las tres particiones.
        joined = np.sort(np.concatenate([self.train, self.val, self.test]))
        if not np.array_equal(joined, np.arange(len(labels))):
            raise ValueError("Hay fotos repetidas o ausentes entre particiones.")

        # Reconocimiento cerrado: toda identidad debe estar en las tres.
        identities = np.unique(labels)
        for name, indices in self.items():
            if not np.array_equal(np.unique(labels[indices]), identities):
                raise ValueError(f"Faltan identidades en {name.upper()}.")


def make_split(labels: np.ndarray, config: SplitConfig = SplitConfig()) -> Split:
    """
    Separa las fotos conservando la proporcion de cada identidad (stratify).

    Primero aparta TEST del total y luego VAL de lo que queda.
    """

    development, test = train_test_split(
        np.arange(len(labels)),
        test_size=config.test_size,
        stratify=labels,
        random_state=config.seed,
    )
    train, val = train_test_split(
        development,
        test_size=config.val_size,
        stratify=labels[development],
        random_state=config.seed,
    )
    split = Split(train=train, val=val, test=test)
    split.validate(labels)
    return split


def _signature(data: FaceData, config: SplitConfig) -> str:
    """
    Huella de la base y de la regla de separacion.

    Usa etiquetas y nombres, no pixeles: distintas versiones de Pillow pueden
    decodificar un .jpg con diferencias minimas sin que cambie la base.
    """

    digest = hashlib.sha256(data.labels.tobytes())
    digest.update("|".join(data.identity_names).encode("utf-8"))
    digest.update(repr(config).encode("utf-8"))
    return digest.hexdigest()


def load_or_create_split(
    data: FaceData,
    config: SplitConfig = SplitConfig(),
    splits_dir: Path = SPLITS_DIR,
) -> Split:
    """
    Devuelve la particion guardada o, si no existe, la crea y la guarda.

    Si el archivo corresponde a otra base o a otra regla, se detiene en vez de
    sobrescribirlo: cambiar las particiones invalida los modelos ya entrenados.
    """

    path = splits_dir / f"{data.name}.npz"
    signature = _signature(data, config)

    if path.exists():
        with np.load(path) as stored:
            if str(stored["signature"]) != signature:
                raise ValueError(
                    f"{path} se creo con otra base o configuracion. Para rehacer "
                    "las particiones, borrelo y vuelva a entrenar todo."
                )
            split = Split(stored["train"], stored["val"], stored["test"])
        split.validate(data.labels)
        return split

    split = make_split(data.labels, config)
    splits_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, signature=signature, **dict(split.items()))
    return split
