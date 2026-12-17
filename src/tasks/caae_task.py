"""Entrenamiento del CAAE: tres actualizaciones por lote."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.config import CAAEConfig
from src.models.caae import CAAE
from src.tasks.base import AutoencoderTask


class CAAETask(AutoencoderTask):
    """
    Dos redes compiten: el discriminador aprende a separar los codigos de una
    normal estandar, y el encoder aprende a que no pueda separarlos.

    Cada paso tiene su optimizador, para que solo cambie la red que le toca.
    """

    model: CAAE
    config: CAAEConfig

    def __init__(self, model: CAAE, config: CAAEConfig) -> None:
        super().__init__(model, config)
        lr = config.learning_rate
        self.opt_rec = torch.optim.Adam(
            [*model.encoder_parameters(), *model.decoder.parameters()], lr=lr
        )
        self.opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=lr)
        # Adam ajusta solo el tamano de cada paso, asi que multiplicar la
        # perdida por lambda no lo cambia. Para que lambda tenga efecto, tambien
        # escala la tasa de aprendizaje de este optimizador.
        self.opt_e = torch.optim.Adam(
            model.encoder_parameters(), lr=lr * config.lambda_adv
        )

    def training_step(self, images: torch.Tensor) -> dict[str, float]:
        return {
            "mse": self._reconstruct(images),
            **self._discriminate(images),
            "loss_adv": self._fool(images),
        }

    def _reconstruct(self, images: torch.Tensor) -> float:
        """Paso 1: encoder y decoder aprenden a reconstruir, como en el CAE."""

        self.opt_rec.zero_grad()
        loss = F.mse_loss(self.model(images), images)
        loss.backward()
        self.opt_rec.step()
        return loss.item()

    def _discriminate(self, images: torch.Tensor) -> dict[str, float]:
        """Paso 2: el discriminador aprende a separar normal (1) de codigo (0)."""

        self.opt_d.zero_grad()
        with torch.no_grad():  # aqui el encoder no aprende
            codes = self.model.encode(images)
        real = self.model.discriminator(torch.randn_like(codes))
        fake = self.model.discriminator(codes)
        loss = F.binary_cross_entropy_with_logits(
            real, torch.ones_like(real)
        ) + F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake))
        loss.backward()
        self.opt_d.step()
        # 0.5 es no distinguirlos (lo buscado); 1 es un discriminador que domina.
        hits = ((real > 0).float().mean() + (fake <= 0).float().mean()) / 2
        return {"loss_d": loss.item(), "d_accuracy": hits.item()}

    def _fool(self, images: torch.Tensor) -> float:
        """Paso 3: el encoder aprende a que sus codigos pasen por normales."""

        self.model.discriminator.requires_grad_(False)  # D solo opina, no cambia
        self.opt_e.zero_grad()
        fake = self.model.discriminator(self.model.encode(images))
        loss = F.binary_cross_entropy_with_logits(fake, torch.ones_like(fake))
        (self.config.lambda_adv * loss).backward()
        self.opt_e.step()
        self.model.discriminator.requires_grad_(True)
        return loss.item()
