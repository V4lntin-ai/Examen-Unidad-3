# Sistema inteligente para un centro de distribución

Examen de la Unidad 3 de Fundamentos de Inteligencia Artificial. Logística Mexicana S.A. de C.V.

Es la versión modular del examen resuelto `p28examenunidad3.py`, separada en un archivo por actividad, con carga masiva en Spark y una interfaz web con Streamlit.

## Actividades

| Archivo | Qué hace |
|---|---|
| `config.py` | Semilla, carpetas, lista de variables e interruptores |
| `generacion_datos.py` | Actividad 1, genera 1,000,000 de envíos con NumPy y Pandas |
| `carga_spark.py` | Carga los envíos en Spark, saca resúmenes y los guarda en Parquet |
| `random_forest.py` | Actividad 2, predice si un envío llega con retraso |
| `kmeans_envios.py` | Actividad 3, agrupa los envíos en 3 grupos |
| `cnn.py` | Actividad 4, red neuronal que reconoce números escritos a mano con MNIST |
| `verificacion.py` | Revisa que todo haya salido bien |
| `main.py` | Corre todo en la terminal |
| `app.py` | La página web con Streamlit |
| `tests/` | Pruebas automáticas |

## Variables de cada envío

`distancia_km`, `peso_kg`, `trafico`, `preparacion_horas`, `paquetes`, `experiencia_conductor`, `antiguedad_vehiculo`, `zona_destino`, `dia_semana`, `entrega_express` y `requiere_firma`. La variable a predecir es `retraso`, que vale 1 si el envío llegó tarde y 0 si no.

## Lo que se agregó respecto a la p28

- Separado en módulos
- Seis variables nuevas en los envíos
- Carga masiva con Spark y guardado en Parquet
- Interfaz web con Streamlit
- Formulario para probar un envío nuevo
- Los modelos guardados se cargan en vez de entrenar cada vez
- Se puede elegir la imagen que ve la CNN o una al azar
- Gráfica de K-Means más clara
- Más métricas y gráficas del Random Forest, K-Means y la CNN
- Pruebas automáticas con pytest

## Cómo correrlo

Se necesita Python 3 y Java para Spark.

Para instalar las librerías, con la versión de PyTorch sin tarjeta de video:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Versión en terminal:

```bash
python main.py
```

Versión web, se abre en http://localhost:8501 (primero hay que correr `main.py`):

```bash
streamlit run app.py
```

Pruebas automáticas:

```bash
python -m pytest
```

La primera vez entrena todos los modelos y descarga MNIST, así que tarda unos minutos. Después los carga de la carpeta `modelos` y arranca más rápido.
