"""
Configuracion central del laboratorio.

Reune las decisiones del protocolo que comparten todos los modelos: bases,
particiones, semillas y presupuesto. Se fijan aqui ANTES de entrenar, para que
ningun experimento use por accidente datos o reglas distintas.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Ensayo rapido: con LAB3_QUICK=1 todo corre con muy pocas epocas y guarda en
# otra carpeta. Sirve para comprobar que nada falle antes de la ejecucion larga.
# Sus resultados no valen como experimento.
QUICK = os.environ.get("LAB3_QUICK") == "1"

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"  # descargas (no se versionan)
RESULTS_DIR = PROJECT_ROOT / ("results_quick" if QUICK else "results")  # la crea main.py (no se versiona)
SPLITS_DIR = RESULTS_DIR / "splits"  # indices TRAIN/VAL/TEST

# ---------------------------------------------------------------------------
# Que se compara
# ---------------------------------------------------------------------------

OLIVETTI = "olivetti"
LFW = "lfw"
DATASETS = (OLIVETTI, LFW)

ENCODERS = ("cae", "cvae", "caae")
LATENT_DIMS = (32, 64)
CLASSIFIERS = ("cnn1d", "fcn")

# ---------------------------------------------------------------------------
# Imagenes
# ---------------------------------------------------------------------------

IMAGE_SIZE = 64

# LFW original mide 250 x 250. El recorte central de 128 x 128, reducido a la
# mitad, entrega exactamente 64 x 64 sin deformar la cara y quita fondo.
LFW_CROP = (slice(61, 189), slice(61, 189))
LFW_RESIZE = 0.5

# Con 20 fotos, la identidad mas pequena queda con unas 12/3/5 fotos en
# TRAIN/VAL/TEST. Con menos, VAL tendria muy pocas para medir macro-F1.
LFW_MIN_FACES = 20

# ---------------------------------------------------------------------------
# Semillas y presupuesto (definidos en el enunciado)
# ---------------------------------------------------------------------------

SEARCH_SEED = 42
FINAL_SEEDS = (42, 123) if QUICK else (42, 123, 2026)
N_TRIALS = 2 if QUICK else 10
MAX_EPOCHS_CLASSIFIER = 2 if QUICK else 50
MAX_EPOCHS_AUTOENCODER = 2 if QUICK else 300
PATIENCE = 10


@dataclass(frozen=True)
class SplitConfig:
    """
    Como se separan las fotos.

    Atributos:
        test_size: fraccion del total reservada para TEST.
        val_size: fraccion de LO RESTANTE (no del total) reservada para VAL.
        seed: semilla de la separacion. Es independiente de la semilla de
            entrenamiento: las particiones no cambian entre repeticiones.

    Con 0.25 y 0.20 resulta 60 % TRAIN, 15 % VAL y 25 % TEST.
    """

    test_size: float = 0.25
    val_size: float = 0.20
    seed: int = SEARCH_SEED

    def __post_init__(self) -> None:
        if not 0.0 < self.test_size < 1.0 or not 0.0 < self.val_size < 1.0:
            raise ValueError("test_size y val_size deben estar en (0, 1).")


@dataclass(frozen=True)
class AutoencoderConfig:
    """
    Entrenamiento de un autoencoder. Es igual para los tres codificadores,
    para que la comparacion entre ellos sea justa.

    Atributos:
        latent_dim: cantidad de valores del codigo z.
        learning_rate, batch_size: parametros de Adam y tamano de lote.
        max_epochs: tope de epocas; normalmente corta antes la parada temprana.
        patience: epocas seguidas sin mejorar el MSE de VAL antes de parar.
    """

    latent_dim: int
    learning_rate: float = 1e-3
    batch_size: int = 32
    max_epochs: int = MAX_EPOCHS_AUTOENCODER
    patience: int = PATIENCE


@dataclass(frozen=True)
class CVAEConfig(AutoencoderConfig):
    """
    Agrega beta: cuanto pesa ordenar los codigos (KL) frente a reconstruir.

    Con beta 0 no se ordena nada; con un beta muy alto el codigo deja de
    depender de la foto (colapso).
    """

    beta: float = 0.1


@dataclass(frozen=True)
class CAAEConfig(AutoencoderConfig):
    """
    Agrega lambda_adv: cuanto empuja el discriminador a los codigos para que
    parezcan una normal, frente a reconstruir bien. Con 0 es igual al CAE.
    """

    lambda_adv: float = 0.1


AUTOENCODER_CONFIGS: dict[str, type[AutoencoderConfig]] = {
    "cae": AutoencoderConfig,
    "cvae": CVAEConfig,
    "caae": CAAEConfig,
}


# Valores que se comparan en VAL para cada encoder regularizado, por base.
TUNING_SEEDS = (42,) if QUICK else (42, 123, 2026)
REGULARIZATION: dict[str, tuple[str, tuple[float, ...]]] = {
    "cvae": ("beta", (0.1, 1.0) if QUICK else (0.01, 0.1, 0.5, 1.0, 4.0)),
    "caae": ("lambda_adv", (0.1, 1.0) if QUICK else (0.01, 0.03, 0.1, 0.3, 1.0)),
}


@dataclass(frozen=True)
class ClassifierConfig:
    """
    Arquitectura y entrenamiento de un clasificador de codigos.

    Los valores por defecto son un punto de partida razonable dentro del
    espacio de busqueda del enunciado; despues los elige Optuna. La FCN no usa
    kernel ni dropout, porque su arquitectura es fija.

    Atributos:
        channels: filtros de la primera convolucion (la segunda usa el doble).
        kernel: cuantas coordenadas vecinas de z mira cada filtro (impar).
        dropout: fraccion de valores que se apagan al azar al entrenar.
        learning_rate, weight_decay, batch_size: parametros de AdamW y lote.
        max_epochs, patience: tope de epocas y espera sin mejorar macro-F1.
    """

    channels: int = 16
    kernel: int = 3
    dropout: float = 0.2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = MAX_EPOCHS_CLASSIFIER
    patience: int = PATIENCE
