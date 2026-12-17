# Laboratorio 3 · Deep Learning

Codificación y reconocimiento de rostros. Un autoencoder convolucional resume
cada foto en un código `z` de 32 o 64 valores, y un clasificador convolucional
1D predice la identidad a partir de ese código.

Se comparan tres codificadores (CAE, CVAE y CAAE) y dos clasificadores (CNN 1D
propia y FCN-1D de tsai) en dos bases: Olivetti y LFW.

## Instalación

```bash
conda env create -f environment.yml
conda activate lab3_dl
```

## Ejecución completa

```bash
python main.py all                       # ambas bases
python main.py all --dataset olivetti    # solo una
```

Hace todo el laboratorio: datos, elección de β y λ, encoders, Optuna, evaluación
final en TEST y reportes. Guarda cada resultado al terminarlo: si se interrumpe,
el mismo comando continúa donde quedó. Usa la GPU si hay una disponible.

### En un servidor Linux

```bash
# 1. Comprobar que el entorno ve la GPU (si dice False, usa la CPU)
python -c "import torch; print(torch.cuda.is_available())"

# 2. Ensayo de pocos minutos; guarda en results_quick/ y no sirve como resultado
LAB3_QUICK=1 python main.py all

# 3. Ejecución real: sigue aunque se cierre la conexión
nohup python main.py all > ejecucion.log 2>&1 &
tail -f ejecucion.log

# 4. Empaquetar lo necesario para el informe y la interfaz
tar czf resultados.tar.gz --exclude=checkpoints results
```

Todos los resultados deben salir del mismo equipo: entre CPU y GPU hay pequeñas
diferencias numéricas. Conviene partir sin una carpeta `results/` previa.

### Reportes

Quedan en `results/reports/<base>/` (se rehacen con `python main.py report
--dataset <base>`, sin volver a entrenar):

- `resumen.csv` y `resumen.tex`: media ± desviación de macro-F1, accuracy, MSE y costo.
- `ejecuciones.csv`: cada semilla por separado, con la configuración base en VAL.
- `optuna.csv`: ganador y pruebas podadas de cada estudio.
- `comparacion.png`, `confusion_*.png`, `reconstrucciones_*.png`, `codigos_2d_*.png`.

## Interfaz web

```bash
streamlit run app/app.py
```

Permite elegir base, codificador, clasificador y una foto de TEST, y muestra la
identidad real, la predicción y la reconstrucción. No entrena: necesita
`results/final/` y `results/autoencoders/`.

## Uso por pasos

La carpeta `results/` no viene en el repositorio: la crean estos comandos al
ejecutarse.

### 1. Datos

```bash
python main.py data                      # ambas bases
python main.py data --dataset olivetti   # solo una
```

Descarga las bases en `dataset/`, fija las particiones y genera:

- `results/splits/<base>.npz`: índices de TRAIN, VAL y TEST (60/15/25). La
  semilla fija hace que siempre se generen iguales.
- `results/data/<base>_identidades.csv`: fotos por persona en cada partición.
- `results/data/<base>_muestras.png`: ejemplos de las fotos ya procesadas.

### 2. Autoencoders

```bash
python main.py autoencoder --dataset olivetti --encoder cae --dim 32
```

`--encoder` puede ser `cae`, `cvae` o `caae`. Entrena con TRAIN y conserva los pesos de la época con menor MSE en VAL. Si la
combinación ya existe, no la repite salvo que se agregue `--force`. Guarda en
`results/autoencoders/<base>/<encoder>_d<dim>_s<semilla>/`:

- `model.pt`: pesos. `summary.json`: configuración, MSE, tiempo y parámetros.
- `history.csv` y `curvas.png`: evolución del error por época.
- `reconstrucciones.png`: fotos de VAL junto a su reconstrucción.

El CVAE necesita β y el CAAE λ. `python main.py all` los elige para cada base con
TRAIN y VAL, comparando cinco valores con 3 semillas, y guarda la comparación en
`results/regularization/<base>/`. Sin esa elección, ambos valen 0,1.

### 3. Clasificadores

```bash
python main.py classifier --dataset olivetti --encoder cae --dim 32 --classifier cnn1d
```

`--classifier` puede ser `cnn1d` (propia) o `fcn` (tsai). Necesita el encoder de esa misma base, dimensión y semilla ya entrenado. Lo
congela, convierte cada foto en su código `z`, normaliza con la media y la
desviación de TRAIN y entrena el clasificador con la configuración base (sin
Optuna). Conserva la época con mayor macro-F1 en VAL. Guarda en
`results/classifiers/<base>/<encoder>_d<dim>_<clasificador>_s<semilla>/`:

- `model.pt`: pesos, media y desviación. `summary.json`: configuración y métricas.
- `history.csv` y `curvas.png`: evolución por época.
- `predicciones_val.csv`: persona real, predicha y confianza de cada foto de VAL.

### 4. Búsqueda con Optuna

```bash
python main.py search --dataset olivetti --encoder cae
python main.py search --dataset olivetti --encoder cae --dim 32 --classifier fcn
```

Ejecuta un estudio de 10 pruebas por dimensión y clasificador (todos, si no se
indican) y maximiza el macro-F1 de VAL. Si se interrumpe, al repetir el comando
continúa con las pruebas que falten. El historial completo está en
`results/search/<base>/optuna.db`; cada estudio guarda además en
`results/search/<base>/<encoder>_d<dim>_<clasificador>/`:

- `trials.csv`: estado, parámetros, mejor época, macro-F1 y tiempo de cada prueba.
- `summary.json`: configuración ganadora y cantidad de pruebas podadas.
- `busqueda.png` y `checkpoints/`: evolución de la búsqueda y pesos por prueba.

## Estado

- [x] Código completo: CAE, CVAE, CAAE, CNN 1D, FCN, Optuna, evaluación e interfaz
- [ ] Ejecución completa en Olivetti y LFW
