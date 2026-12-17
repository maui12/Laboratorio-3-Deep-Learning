"""Reglas de entrenamiento de cada modelo."""

from src.tasks.classification_task import ClassificationTask
from src.tasks.factory import build_task

__all__ = ["ClassificationTask", "build_task"]
