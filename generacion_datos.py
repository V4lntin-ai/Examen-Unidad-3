# ============================================================
# generacion_datos.py - ACTIVIDAD 1: Generacion de datos
#
# Genera los envios simulados con las 5 variables originales
# del examen mas 6 variables nuevas de un centro de distribucion.
# ============================================================

import numpy as np
import pandas as pd

import config

# Intercepto de la puntuacion de riesgo. El original era -3.8;
# se recalibro a -4.0 para que, con los terminos nuevos, la
# proporcion de retrasos se mantenga cercana a la del examen
# (original: 91.14 %, con -4.0: 91.24 %, con -4.1: 90.87 %).
INTERCEPTO = -4.0


def calcular_puntuacion(datos):
    """
    Calcula la puntuacion de riesgo de retraso de cada envio.

    Los terminos "(variable - valor)" marcan el valor normal:
    por encima suma riesgo y por debajo lo resta. Los cinco
    primeros terminos son los del examen original.
    """
    dia_critico = datos["dia_semana"].isin([0, 4]).astype(int)

    return (
        INTERCEPTO
        + 0.85 * (datos["distancia_km"] / 100)
        + 0.32 * (datos["trafico"] - 5)
        + 0.55 * (datos["preparacion_horas"] - 2)
        + 0.08 * ((datos["peso_kg"] - 20) / 5)
        + 0.18 * (datos["paquetes"] - 2)
        # Variables nuevas
        - 0.04 * (datos["experiencia_conductor"] - 10)
        + 0.06 * (datos["antiguedad_vehiculo"] - 5)
        + 0.30 * (datos["zona_destino"] - 1)
        + 0.35 * dia_critico
        - 0.30 * datos["entrega_express"]
        + 0.25 * datos["requiere_firma"]
    )


def generar_datos(total=None, semilla=None):
    """Genera el DataFrame de envios con la variable objetivo 'retraso'."""
    total = config.TOTAL_ENVIOS if total is None else total
    semilla = config.SEMILLA if semilla is None else semilla

    # Mismo generador y mismo orden que el original, por lo que
    # las cinco variables originales son identicas a las del examen.
    np.random.seed(semilla)

    datos = pd.DataFrame({
        "distancia_km": np.random.uniform(1, 1500, total),
        "peso_kg": np.random.uniform(0.1, 40, total),
        "trafico": np.random.randint(1, 11, total),
        "preparacion_horas": np.random.uniform(0.1, 12, total),
        "paquetes": np.random.randint(1, 21, total),
    })

    # Variables nuevas.
    datos["experiencia_conductor"] = np.random.randint(0, 31, total)
    datos["antiguedad_vehiculo"] = np.random.randint(0, 16, total)
    datos["zona_destino"] = np.random.choice(
        [1, 2, 3], size=total, p=[0.50, 0.30, 0.20]
    )
    datos["dia_semana"] = np.random.randint(0, 7, total)
    datos["entrega_express"] = (np.random.random(total) < 0.20).astype(int)
    datos["requiere_firma"] = (np.random.random(total) < 0.30).astype(int)

    # Puntuacion -> probabilidad (sigmoide) -> retraso 0/1.
    puntuacion = calcular_puntuacion(datos)
    probabilidad = 1 / (1 + np.exp(-puntuacion))

    datos[config.OBJETIVO] = (
        np.random.random(total) < probabilidad
    ).astype(int)

    return datos


def resumen_datos(datos):
    """Regresa las tablas descriptivas que antes solo se imprimian."""
    conteo = datos[config.OBJETIVO].value_counts().sort_index()
    return {
        "primeros": datos.head(),
        "descripcion": datos.describe().T,
        "nulos": int(datos.isnull().sum().sum()),
        "conteo_retrasos": conteo,
        "porcentaje_retrasos": float(datos[config.OBJETIVO].mean() * 100),
    }


def guardar_csv(datos, ruta=None):
    """Guarda los envios en CSV, igual que el programa original."""
    ruta = config.RUTA_CSV if ruta is None else ruta
    datos.to_csv(ruta, index=False)
    return ruta
