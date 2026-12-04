# Sistema inteligente de distribución — versión modular

Examen de la Unidad 3 de *Fundamentos de Inteligencia Artificial*. Parte del programa
monolítico `p28examenunidad3.py`, que se conserva sin cambios como referencia, y lo
divide en módulos independientes con estas mejoras:

- Seis variables nuevas en los envíos simulados.
- Carga masiva con PySpark y almacenamiento en Parquet.
- Métricas adicionales del Random Forest: ROC-AUC, línea base y análisis de umbral.
- Justificación del número de grupos de K-Means (método del codo y silueta) y una gráfica más clara.
- Análisis de errores de la CNN y predicción de cualquier imagen con su nivel de seguridad.
- Reutilización de los modelos guardados.
- Interfaz web en Streamlit para probar envíos nuevos.
- Pruebas automáticas con pytest.

## Estructura

| Archivo | Responsabilidad |
|---|---|
| `config.py` | Semilla, rutas, listas de variables e interruptores |
| `generacion_datos.py` | Actividad 1: genera los envíos simulados |
| `carga_spark.py` | Carga masiva con Spark, agregaciones y Parquet |
| `random_forest.py` | Actividad 2: entrena o carga, evalúa y predice envíos nuevos |
| `kmeans_envios.py` | Actividad 3: segmentación, evaluación de k y gráficas |
| `cnn.py` | Actividad 4: red convolucional con MNIST |
| `verificacion.py` | Actividad 5: validaciones con `assert` |
| `main.py` | Ejecuta todo en orden desde la terminal |
| `app.py` | Interfaz web (Streamlit) |
| `.streamlit/config.toml` | Tema visual de la interfaz: colores, tipografía y bordes |
| `tests/` | Pruebas automáticas |

## Ejecución

Requiere Python 3.12 y Java 17 o superior, que Spark necesita.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python main.py            # genera datos, entrena y guarda resultados
streamlit run app.py      # interfaz web en http://localhost:8501
python -m pytest -v       # pruebas automáticas
```

Interruptores, que se pasan como variables de entorno:

| Variable | Valor por defecto | Efecto |
|---|---|---|
| `TOTAL_ENVIOS` | 1000000 | Cantidad de envíos a generar |
| `EJECUTAR_CNN` | 1 | `0` omite la red neuronal |
| `EJECUTAR_SPARK` | 1 | `0` omite la carga con Spark |
| `REENTRENAR` | 0 | `1` entrena de nuevo aunque existan modelos guardados |

Ejemplo de prueba rápida:

```bash
TOTAL_ENVIOS=50000 EJECUTAR_CNN=0 python main.py
```
