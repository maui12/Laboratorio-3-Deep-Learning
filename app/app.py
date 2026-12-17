"""
Interfaz web del laboratorio. Solo usa modelos ya entrenados.

    streamlit run app/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import load_faces, load_or_create_split  # noqa: E402
from src.inference import ModelKey, Recognizer, available_models  # noqa: E402

DATASET_NAMES = {"olivetti": "Olivetti", "lfw": "LFW"}
CLASSIFIER_NAMES = {"cnn1d": "CNN 1D propia", "fcn": "FCN-1D (tsai)"}


@st.cache_resource(show_spinner="Cargando fotos...")
def get_data(dataset: str):
    data = load_faces(dataset)
    return data, load_or_create_split(data).test


@st.cache_resource(show_spinner="Cargando modelo...")
def get_recognizer(key: ModelKey) -> Recognizer:
    return Recognizer(key)


def choose_model(models: list[ModelKey]) -> ModelKey:
    """Cada opcion muestra solo lo que esta entrenado para lo ya elegido."""

    st.sidebar.header("Modelo")
    steps = (
        ("dataset", "Base", lambda v: DATASET_NAMES[v]),
        ("encoder", "Codificador", str.upper),
        ("classifier", "Clasificador", lambda v: CLASSIFIER_NAMES[v]),
        ("latent_dim", "Tamaño del código z", lambda v: f"{v} valores"),
        ("seed", "Semilla de entrenamiento", str),
    )
    for field, label, show in steps:
        options = list(dict.fromkeys(getattr(model, field) for model in models))
        chosen = st.sidebar.selectbox(label, options, format_func=show)
        models = [model for model in models if getattr(model, field) == chosen]
    return models[0]


def choose_photo(data, test: np.ndarray, dataset: str) -> int:
    """Elige una foto de TEST: ningun modelo la vio al entrenar."""

    st.sidebar.header("Foto")
    people = np.unique(data.labels[test]).tolist()
    person = st.sidebar.selectbox(
        "Persona",
        people,
        format_func=lambda label: data.identity_names[label],
        key=f"persona_{dataset}",
    )
    photos = test[data.labels[test] == person]
    number = st.sidebar.selectbox(
        "Foto de prueba", range(len(photos)), format_func=lambda i: f"Foto {i + 1}"
    )
    return int(photos[number])


def main() -> None:
    st.set_page_config(page_title="Reconocimiento de rostros", layout="wide")
    st.title("Reconocimiento de rostros")
    st.caption("La foto se comprime en un código z y un clasificador 1D dice quién es.")

    models = available_models()
    if not models:
        st.error(
            "No hay modelos finales en `results/`. Ejecuta `python main.py all` "
            "o copia la carpeta `results/` del servidor."
        )
        st.stop()

    key = choose_model(models)
    data, test = get_data(key.dataset)
    index = choose_photo(data, test, key.dataset)
    photo, real = data.images[index], int(data.labels[index])
    result = get_recognizer(key).recognize(photo)
    predicted = result.candidates[0][0]

    original, rebuilt, answer = st.columns(3)
    with original:
        st.subheader("Foto original")
        st.image(photo[0], width="stretch", clamp=True)
        st.write(f"Identidad real: **{data.identity_names[real]}**")
    with rebuilt:
        st.subheader("Reconstrucción")
        st.image(result.reconstruction, width="stretch", clamp=True)
        error = float(np.mean((result.reconstruction - photo[0]) ** 2))
        st.write(f"Error por píxel (MSE): **{error:.4f}**".replace(".", ","))
    with answer:
        st.subheader("Predicción")
        if predicted == real:
            st.success(f"{data.identity_names[predicted]} · Acierto")
        else:
            st.error(f"{data.identity_names[predicted]} · Error")
        st.write("Personas más probables:")
        for label, probability in result.candidates:
            st.progress(
                probability, text=f"{data.identity_names[label]}: {probability:.0%}"
            )

    st.caption(
        "El modelo solo conoce a las personas de la base elegida: "
        "siempre responde con una de ellas."
    )


main()
