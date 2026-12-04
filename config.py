# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# config.py - Configuracion central del proyecto
#
# Todos los modulos importan de aqui la semilla, las rutas,
# las listas de variables y los interruptores. Asi cada valor
# se define una sola vez.
# ============================================================

import os

import matplotlib

# Backend sin ventanas: las graficas solo se guardan como PNG.
# Necesario para ejecutar en terminal, en pruebas y en Streamlit.
matplotlib.use("Agg")

import numpy as np
import torch


def _leer_bool(nombre, valor_defecto):
    """Lee un interruptor desde una variable de entorno (1/0, true/false)."""
    valor = os.environ.get(nombre)
    if valor is None:
        return valor_defecto
    return valor.strip().lower() in ("1", "true", "si", "yes")


# ------------------------------------------------------------
# Semilla y tamano de los datos
# ------------------------------------------------------------

SEMILLA = 42

# Se puede reducir con la variable de entorno TOTAL_ENVIOS
# para pruebas rapidas; el valor del examen es 1,000,000.
TOTAL_ENVIOS = int(os.environ.get("TOTAL_ENVIOS", 1_000_000))

# ------------------------------------------------------------
# Interruptores
# ------------------------------------------------------------

# False permite trabajar primero con las actividades 1, 2 y 3.
EJECUTAR_CNN = _leer_bool("EJECUTAR_CNN", True)

# True obliga a entrenar de nuevo aunque existan modelos guardados.
REENTRENAR = _leer_bool("REENTRENAR", False)

# True ejecuta la carga masiva con Spark (requiere Java).
EJECUTAR_SPARK = _leer_bool("EJECUTAR_SPARK", True)

# ------------------------------------------------------------
# Rutas (absolutas, para no depender del directorio actual)
# ------------------------------------------------------------

DIR_PROYECTO = os.path.dirname(os.path.abspath(__file__))

# Las pruebas automaticas redirigen las salidas a una carpeta
# temporal con DIR_SALIDA para no sobrescribir los modelos reales.
DIR_SALIDA = os.environ.get("DIR_SALIDA", DIR_PROYECTO)

DIR_DATOS = os.path.join(DIR_SALIDA, "datos")
DIR_MODELOS = os.path.join(DIR_SALIDA, "modelos")
DIR_RESULTADOS = os.path.join(DIR_SALIDA, "resultados")

# MNIST siempre se guarda en el proyecto para descargarlo una vez.
DIR_MNIST = os.path.join(DIR_PROYECTO, "datos", "MNIST")

RUTA_CSV = os.path.join(DIR_DATOS, "envios_logistica.csv")
RUTA_PARQUET = os.path.join(DIR_DATOS, "envios_logistica.parquet")

RUTA_RF = os.path.join(DIR_MODELOS, "random_forest.joblib")
RUTA_KMEANS = os.path.join(DIR_MODELOS, "kmeans.joblib")
RUTA_ESCALADOR = os.path.join(DIR_MODELOS, "escalador.joblib")
RUTA_CNN = os.path.join(DIR_MODELOS, "cnn_logistica.pth")

RUTA_RESUMEN = os.path.join(DIR_RESULTADOS, "resumen.json")

# ------------------------------------------------------------
# Variables del problema
# ------------------------------------------------------------

VARIABLES_ORIGINALES = [
    "distancia_km",
    "peso_kg",
    "trafico",
    "preparacion_horas",
    "paquetes",
]

VARIABLES_NUEVAS = [
    "experiencia_conductor",
    "antiguedad_vehiculo",
    "zona_destino",
    "dia_semana",
    "entrega_express",
    "requiere_firma",
]

# Lista unica que usan el Random Forest, la tabla de importancias
# y el formulario de la interfaz.
VARIABLES = VARIABLES_ORIGINALES + VARIABLES_NUEVAS

# K-Means solo usa variables numericas continuas u ordinales.
# Se excluyen las binarias (dominarian la distancia una vez
# estandarizadas), la zona (categoria sin orden de distancia)
# y el dia de la semana (ciclico: domingo y lunes son vecinos).
VARIABLES_KMEANS = [
    "distancia_km",
    "peso_kg",
    "trafico",
    "preparacion_horas",
    "paquetes",
    "experiencia_conductor",
    "antiguedad_vehiculo",
]

OBJETIVO = "retraso"

N_CLUSTERS = 3

# Descripcion de cada variable para el formulario y el reporte.
# tipo: "float", "int" o "opciones" (diccionario valor -> etiqueta).
# seccion: bloque del formulario en el que aparece la variable.
DESCRIPCION_VARIABLES = {
    "distancia_km": {"tipo": "float", "min": 1.0, "max": 1500.0,
                     "defecto": 750.0, "seccion": "Ruta",
                     "etiqueta": "Distancia (km)",
                     "ayuda": "Entre 1 y 1,500 km"},
    "trafico": {"tipo": "int", "min": 1, "max": 10,
                "defecto": 5, "seccion": "Ruta",
                "etiqueta": "Nivel de tráfico",
                "ayuda": "1 = fluido, 10 = saturado"},
    "zona_destino": {"tipo": "opciones", "defecto": 1, "seccion": "Ruta",
                     "opciones": {1: "Urbana", 2: "Suburbana", 3: "Rural"},
                     "etiqueta": "Zona de destino"},
    "dia_semana": {"tipo": "opciones", "defecto": 2, "seccion": "Ruta",
                   "opciones": {0: "Lunes", 1: "Martes", 2: "Miércoles",
                                3: "Jueves", 4: "Viernes", 5: "Sábado",
                                6: "Domingo"},
                   "etiqueta": "Día de salida"},
    "peso_kg": {"tipo": "float", "min": 0.1, "max": 40.0,
                "defecto": 20.0, "seccion": "Pedido",
                "etiqueta": "Peso (kg)",
                "ayuda": "Entre 0.1 y 40 kg"},
    "paquetes": {"tipo": "int", "min": 1, "max": 20,
                 "defecto": 10, "seccion": "Pedido",
                 "etiqueta": "Número de paquetes",
                 "ayuda": "Entre 1 y 20"},
    "preparacion_horas": {"tipo": "float", "min": 0.1, "max": 12.0,
                          "defecto": 6.0, "seccion": "Pedido",
                          "etiqueta": "Preparación en almacén (h)",
                          "ayuda": "Entre 0.1 y 12 horas"},
    "entrega_express": {"tipo": "opciones", "defecto": 0, "seccion": "Pedido",
                        "opciones": {0: "No", 1: "Sí"},
                        "etiqueta": "Entrega express"},
    "requiere_firma": {"tipo": "opciones", "defecto": 0, "seccion": "Pedido",
                       "opciones": {0: "No", 1: "Sí"},
                       "etiqueta": "Requiere firma de recibido"},
    "experiencia_conductor": {"tipo": "int", "min": 0, "max": 30,
                              "defecto": 10, "seccion": "Operación",
                              "etiqueta": "Experiencia del conductor (años)",
                              "ayuda": "Entre 0 y 30 años"},
    "antiguedad_vehiculo": {"tipo": "int", "min": 0, "max": 15,
                            "defecto": 5, "seccion": "Operación",
                            "etiqueta": "Antigüedad del vehículo (años)",
                            "ayuda": "Entre 0 y 15 años"},
}

# Ejemplos para cargar en el formulario con un solo clic.
ENVIOS_EJEMPLO = {
    "Bajo riesgo": {
        "distancia_km": 120.0, "trafico": 2, "zona_destino": 1,
        "dia_semana": 2, "peso_kg": 8.0, "paquetes": 2,
        "preparacion_horas": 1.0, "entrega_express": 1, "requiere_firma": 0,
        "experiencia_conductor": 20, "antiguedad_vehiculo": 2,
    },
    "Alto riesgo": {
        "distancia_km": 1200.0, "trafico": 9, "zona_destino": 3,
        "dia_semana": 4, "peso_kg": 35.0, "paquetes": 18,
        "preparacion_horas": 10.0, "entrega_express": 0, "requiere_firma": 1,
        "experiencia_conductor": 1, "antiguedad_vehiculo": 14,
    },
}


def crear_carpetas():
    """Crea las carpetas de datos, modelos y resultados."""
    for carpeta in (DIR_DATOS, DIR_MODELOS, DIR_RESULTADOS, DIR_MNIST):
        os.makedirs(carpeta, exist_ok=True)


def fijar_semillas():
    """Fija las semillas para que los resultados sean reproducibles."""
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
