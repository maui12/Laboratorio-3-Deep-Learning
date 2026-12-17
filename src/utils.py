"""Utilidades transversales: semillas y dispositivo."""

import platform
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fija semillas de Python, NumPy y PyTorch para reproducibilidad."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # La GPU elige siempre el mismo algoritmo, aunque no sea el mas rapido.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_name: str = "auto") -> torch.device:
    """Convierte 'cpu', 'cuda' o 'auto' en un torch.device valido."""

    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Se solicito CUDA, pero no hay GPU disponible.")
    return device


def describe_device(device: torch.device) -> str:
    """Nombre del equipo, para informar el costo de cada experimento."""

    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    cpuinfo = Path("/proc/cpuinfo")  # en Linux, platform no da el modelo
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()
