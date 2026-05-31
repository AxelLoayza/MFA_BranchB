# Entrenamiento rápido LSTM (desarrollo)

Este README explica cómo correr un entrenamiento ligero para probar la integración de validación biométrica.

Requisitos mínimos:
- Python 3.8+
- `tensorflow`, `numpy`

Instalación (ejemplo):
```bash
python -m venv .venv
.venv\Scripts\activate    # Windows
pip install --upgrade pip
pip install tensorflow numpy
```

Ejecutar entrenamiento rápido:
```bash
python train_quick.py --data-dir PATH/TO/Task2_Preprocesado --epochs 5 --subset 400
```

Flujo recomendado para TASK2:
```bash
# 1) Exportar sólo las 4 columnas base desde el dataset crudo
python scripts/task2_core_fields_pipeline.py --input-dir PATH/TO/TASK2_RAW --output-dir PATH/TO/Task2_CoreFields

# 2) Construir tensores de entrenamiento y, si quieres, entrenar el LSTM
python scripts/task2_training_pipeline.py --input-dir PATH/TO/Task2_CoreFields --output-dir PATH/TO/Task2_Training --fit

# 3) Generar el reporte del ciclo con README y gráficos
python scripts/task2_cycle_report.py --training-dir PATH/TO/Task2_Training --report-dir PATH/TO/Task2_Reports

# 4) Entrenar embeddings para comparación en inferencia real
python scripts/task2_embedding_pipeline.py --input-dir PATH/TO/Task2_CoreFields --output-dir PATH/TO/Task2_Embedding --epochs 8
```

El primer script deja el dataset homogéneo sin tocar el runtime de la API. El segundo script transforma esas muestras en tensores `(400, 8)` y genera los splits de entrenamiento.
El tercer script lee el último reporte y crea un nuevo README de ciclo con gráficos SVG útiles.
El cuarto script entrena un encoder de embeddings con triplet loss y guarda un prototipo por usuario para login/inferencia.

En el dataset TXT crudo de TASK2, cada archivo suele traer una primera línea con el número de puntos y luego filas con 7 columnas; el exportador toma `x`, `y`, `t` y `pressure` desde esa estructura y descarta el resto.

Si tu dataset TASK2 todavía está crudo y trae más de las 4 columnas base, primero separa sólo el núcleo `[x, y, t, p]` con el pipeline aislado:

```bash
python scripts/task2_core_fields_pipeline.py --input-dir PATH/TO/TASK2_RAW --output-dir PATH/TO/Task2_CoreFields
```

Ese paso no toca el flujo de la API ni el preprocesado de producción; sólo deja el dataset en un formato limpio y uniforme.

Salida:
- `cloud_service/private/models/lstm_quick.h5` — modelo de prueba guardado.

Notas:
- Este script entrena un clasificador softmax (por usuario) en vez de la arquitectura de triplet-loss usada en producción. Es suficiente para pruebas rápidas y smoke tests.
- Si no tienes los archivos `X_features.npy` y `Y_user.npy`, copia la carpeta `Task2_Preprocesado` al lugar indicado o pasa su path con `--data-dir`.
- Si vienes desde datos crudos, ejecuta primero `scripts/task2_core_fields_pipeline.py` y luego usa la carpeta resultante en tu siguiente etapa de entrenamiento.
- Si ya tienes `Task2_CoreFields`, usa `scripts/task2_training_pipeline.py` para preparar los tensores y el modelo.
- Si quieres comparar firmas en inferencia real, usa `scripts/task2_embedding_pipeline.py` y luego guarda los centroides o medoids en la carpeta `embeddings/`.
