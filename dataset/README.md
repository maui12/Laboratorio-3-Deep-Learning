# dataset

Aquí quedan las bases descargadas. No se suben a Git; solo este README.

Desde la raíz del proyecto, con el entorno activado:

```bash
python main.py data
```

La primera vez se necesita Internet; después se leen desde esta carpeta.

| Base | Origen | Descarga | Preprocesamiento |
|---|---|---|---|
| Olivetti | `sklearn.datasets.fetch_olivetti_faces` | 4 MB | Ninguno: ya viene en gris, 64 × 64 y valores en [0, 1] |
| LFW (*funneled*) | `sklearn.datasets.fetch_lfw_people` | 243 MB | Recorte central de 128 × 128, reducción a 64 × 64, promedio a gris y valores en [0, 1] |

En LFW solo se usan las personas con al menos 20 fotos (`LFW_MIN_FACES` en
`src/config.py`).
