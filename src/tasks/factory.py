"""Asocia cada autoencoder con su forma de entrenar."""

from __future__ import annotations

from src.config import AutoencoderConfig
from src.models.blocks import FaceAutoencoder
from src.tasks.base import AutoencoderTask
from src.tasks.caae_task import CAAETask
from src.tasks.cae_task import CAETask
from src.tasks.cvae_task import CVAETask

TASKS: dict[str, type[AutoencoderTask]] = {
    "cae": CAETask,
    "cvae": CVAETask,
    "caae": CAAETask,
}


def build_task(
    name: str, model: FaceAutoencoder, config: AutoencoderConfig
) -> AutoencoderTask:
    return TASKS[name](model, config)
