"""Busqueda de hiperparametros de un clasificador con Optuna."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import optuna
import pandas as pd
import torch
from optuna.trial import FrozenTrial, TrialState

from src.config import SEARCH_SEED, ClassifierConfig
from src.models import save_classifier
from src.training.codes import CodeSet
from src.training.trainer import fit_classifier

# run_study ya informa cada prueba en una linea; se evita el registro duplicado.
optuna.logging.set_verbosity(optuna.logging.WARNING)


def suggest_config(trial: optuna.Trial, classifier: str) -> ClassifierConfig:
    """
    Espacio de busqueda del enunciado, fijado antes de mirar resultados.

    Kernel y dropout solo se buscan en la CNN propia: la FCN los trae fijos.
    """

    params = {
        "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32]),
        "channels": trial.suggest_categorical("channels", [16, 32]),
    }
    if classifier == "cnn1d":
        params["kernel"] = trial.suggest_categorical("kernel", [3, 5])
        params["dropout"] = trial.suggest_categorical("dropout", [0.0, 0.2, 0.4])
    return ClassifierConfig(**params)


def open_study(name: str, storage_path: Path) -> optuna.Study:
    """
    Crea el estudio o continua uno guardado con el mismo nombre.

    - TPE: tras 3 pruebas al azar, propone valores parecidos a los que mejor
      resultaron.
    - MedianPruner: desde la epoca 10 y cada 5, corta las pruebas que van peor
      que la mediana de las anteriores.
    """

    storage_path.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=name,
        storage=f"sqlite:///{storage_path.as_posix()}",
        load_if_exists=True,
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=3, n_warmup_steps=10, interval_steps=5
        ),
    )
    # Al continuar se cambia la semilla; con la misma, se repetirian las
    # primeras propuestas en vez de probar otras nuevas.
    study.sampler = optuna.samplers.TPESampler(
        seed=SEARCH_SEED + len(study.trials), n_startup_trials=3
    )
    # Una prueba que quedo a medias (computador apagado) cuenta como fallida.
    for trial in study.get_trials(states=(TrialState.RUNNING,)):
        study.tell(trial.number, state=TrialState.FAIL)
    return study


def run_study(
    study: optuna.Study,
    classifier: str,
    codes: CodeSet,
    checkpoints: Path,
    n_trials: int,
    device: torch.device,
) -> None:
    """Completa el estudio hasta n_trials, contando las podadas y fallidas."""

    checkpoints.mkdir(parents=True, exist_ok=True)

    def objective(trial: optuna.Trial) -> float:
        config = suggest_config(trial, classifier)

        def report(epoch: int, score: float) -> bool:
            trial.report(score, step=epoch)
            return trial.should_prune()

        # Todas las pruebas usan la misma semilla: asi, las diferencias se deben
        # a la configuracion y no a los pesos iniciales.
        model, result = fit_classifier(
            classifier, config, codes, SEARCH_SEED, device, report
        )
        path = checkpoints / f"trial_{trial.number:02d}.pt"
        save_classifier(
            model,
            classifier,
            codes.latent_dim,
            codes.num_classes,
            config,
            codes.normalizer.mean,
            codes.normalizer.std,
            path,
        )
        for key, value in {
            "best_val_macro_f1": result.best_value,
            "best_epoch": result.best_epoch,
            "epochs_run": len(result.history),
            "seconds": round(result.seconds, 2),
            "parameters": sum(p.numel() for p in model.parameters()),
            "seed": SEARCH_SEED,
            "checkpoint": path.name,
            "config": asdict(config),
        }.items():
            trial.set_user_attr(key, value)
        if result.stopped:
            raise optuna.TrialPruned()
        return result.best_value

    def show(_: optuna.Study, trial: FrozenTrial) -> None:
        score = trial.user_attrs.get("best_val_macro_f1", float("nan"))
        epochs = trial.user_attrs.get("epochs_run", 0)
        print(f"    {trial.number:2d} {trial.state.name:9s} {score:.3f} ({epochs} ep.)")

    remaining = max(0, n_trials - len(study.trials))
    # Si una prueba falla se registra como tal y la busqueda sigue.
    study.optimize(
        objective, n_trials=remaining, callbacks=[show], catch=(RuntimeError,)
    )


def trials_table(study: optuna.Study) -> pd.DataFrame:
    """Una fila por prueba, incluidas las podadas y fallidas."""

    rows = []
    for trial in study.trials:
        attrs = {k: v for k, v in trial.user_attrs.items() if k != "config"}
        rows.append(
            {"trial": trial.number, "state": trial.state.name, **trial.params, **attrs}
        )
    return pd.DataFrame(rows)
