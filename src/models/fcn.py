"""FCN-1D de referencia, cargada desde tsai (biblioteca basada en PyTorch)."""

from __future__ import annotations

import warnings

import torch.nn as nn

with warnings.catch_warnings():
    # Aviso interno de tsai/fastai sobre torch.jit; no afecta a la FCN.
    warnings.filterwarnings("ignore", message=".*torch.jit.script.*")
    from tsai.models.FCN import FCN


def build_fcn(num_classes: int, width: int) -> nn.Module:
    """
    Codigo [B, 1, d] -> un puntaje por persona [B, C].

    Son tres bloques Conv1d + BatchNorm + ReLU con [w, 2w, w] canales y kernels
    7, 5 y 3. Luego promedia a lo largo de z, asi que la cantidad de pesos no
    depende de d. La arquitectura es fija, pero los pesos parten de cero.
    """

    return FCN(c_in=1, c_out=num_classes, layers=[width, 2 * width, width], kss=[7, 5, 3])
