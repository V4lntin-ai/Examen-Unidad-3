# ============================================================
# random_forest.py - ACTIVIDAD 2: Aprendizaje supervisado
#
# Entrena (o carga) un Random Forest que predice si un envio
# llegara con retraso, lo evalua y permite predecir envios nuevos.
# ============================================================

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

import config

# Mismos hiperparametros que el programa original.
PARAMETROS_RF = {
    "n_estimators": 100,
    "max_depth": 18,
    "min_samples_split": 10,
    "min_samples_leaf": 5,
    "class_weight": "balanced",
    "random_state": config.SEMILLA,
    "n_jobs": -1,
}

UMBRALES = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]


def dividir_datos(datos):
    """Division 80/20 estratificada, igual que el original."""
    X = datos[config.VARIABLES]
    y = datos[config.OBJETIVO]
    return train_test_split(
        X, y, test_size=0.20, random_state=config.SEMILLA, stratify=y
    )


def obtener_modelo(X_train, y_train, ruta=None, reentrenar=None):
    """
    Carga el modelo guardado si existe; si no, lo entrena y lo guarda.
    Regresa (modelo, fue_entrenado).
    """
    ruta = config.RUTA_RF if ruta is None else ruta
    reentrenar = config.REENTRENAR if reentrenar is None else reentrenar

    if os.path.exists(ruta) and not reentrenar:
        modelo = joblib.load(ruta)
        # Si las variables cambiaron, el modelo guardado ya no sirve.
        if list(getattr(modelo, "feature_names_in_", [])) == config.VARIABLES:
            return modelo, False

    modelo = RandomForestClassifier(**PARAMETROS_RF)
    modelo.fit(X_train, y_train)
    # compress=3 reduce el tamano del archivo en disco.
    joblib.dump(modelo, ruta, compress=3)
    return modelo, True


def analizar_umbrales(y_test, probabilidades):
    """Metricas de cada clase al mover el umbral de decision."""
    filas = []
    for umbral in UMBRALES:
        pred = (probabilidades >= umbral).astype(int)
        filas.append({
            "umbral": umbral,
            "accuracy": accuracy_score(y_test, pred),
            "recall_retraso": recall_score(y_test, pred, zero_division=0),
            "recall_a_tiempo": recall_score(
                y_test, pred, pos_label=0, zero_division=0
            ),
            "precision_a_tiempo": precision_score(
                y_test, pred, pos_label=0, zero_division=0
            ),
        })
    return pd.DataFrame(filas)


def graficar_matriz(matriz, ruta):
    plt.figure(figsize=(7, 5))
    plt.imshow(matriz, cmap="Blues")
    plt.title("Matriz de confusion - Random Forest")
    plt.xlabel("Prediccion")
    plt.ylabel("Valor real")
    plt.xticks([0, 1], ["A tiempo", "Retrasado"])
    plt.yticks([0, 1], ["A tiempo", "Retrasado"])
    limite = matriz.max() / 2
    for i in range(2):
        for j in range(2):
            plt.text(
                j, i, f"{matriz[i, j]:,}", ha="center", va="center",
                color="white" if matriz[i, j] > limite else "black",
            )
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(ruta, dpi=120)
    plt.close()


def graficar_roc(y_test, probabilidades, auc, ruta):
    fpr, tpr, _ = roc_curve(y_test, probabilidades)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"Random Forest (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Azar (AUC = 0.5)")
    plt.xlabel("Tasa de falsos positivos")
    plt.ylabel("Tasa de verdaderos positivos (recall)")
    plt.title("Curva ROC - Random Forest")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ruta, dpi=120)
    plt.close()


def graficar_importancias(importancias, ruta):
    orden = importancias.sort_values("importancia")
    colores = [
        "#d9822b" if v in config.VARIABLES_NUEVAS else "#3b6ea5"
        for v in orden["variable"]
    ]
    plt.figure(figsize=(8, 5))
    plt.barh(orden["variable"], orden["importancia"], color=colores)
    plt.xlabel("Importancia")
    plt.title("Importancia de variables (azul: original, naranja: nueva)")
    plt.tight_layout()
    plt.savefig(ruta, dpi=120)
    plt.close()


def entrenar_y_evaluar(datos):
    """Ejecuta la actividad 2 completa y regresa sus resultados."""
    X_train, X_test, y_train, y_test = dividir_datos(datos)

    modelo, entrenado = obtener_modelo(X_train, y_train)

    predicciones = modelo.predict(X_test)
    probabilidades = modelo.predict_proba(X_test)[:, 1]

    metricas = {
        "accuracy": accuracy_score(y_test, predicciones),
        "precision": precision_score(y_test, predicciones, zero_division=0),
        "recall": recall_score(y_test, predicciones, zero_division=0),
        "f1": f1_score(y_test, predicciones, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilidades),
        # Linea base: un modelo que siempre responde "retraso".
        "accuracy_linea_base": float(y_test.mean()),
    }

    reporte = pd.DataFrame(
        classification_report(
            y_test, predicciones, zero_division=0,
            target_names=["A tiempo", "Retrasado"], output_dict=True,
        )
    ).T

    matriz = confusion_matrix(y_test, predicciones, labels=[0, 1])

    importancias = pd.DataFrame({
        "variable": config.VARIABLES,
        "importancia": modelo.feature_importances_,
    }).sort_values("importancia", ascending=False).reset_index(drop=True)
    importancias["tipo"] = np.where(
        importancias["variable"].isin(config.VARIABLES_NUEVAS),
        "Nueva", "Original",
    )

    umbrales = analizar_umbrales(y_test, probabilidades)

    # Archivos de salida.
    graficar_matriz(
        matriz, os.path.join(config.DIR_RESULTADOS, "matriz_confusion.png")
    )
    graficar_roc(
        y_test, probabilidades, metricas["roc_auc"],
        os.path.join(config.DIR_RESULTADOS, "curva_roc.png"),
    )
    graficar_importancias(
        importancias,
        os.path.join(config.DIR_RESULTADOS, "importancia_variables.png"),
    )
    importancias.to_csv(
        os.path.join(config.DIR_RESULTADOS, "importancia_variables.csv"),
        index=False,
    )
    umbrales.to_csv(
        os.path.join(config.DIR_RESULTADOS, "analisis_umbrales.csv"),
        index=False,
    )
    reporte.to_csv(
        os.path.join(config.DIR_RESULTADOS, "reporte_clasificacion.csv")
    )

    return {
        "modelo": modelo,
        "entrenado": entrenado,
        "n_entrenamiento": len(X_train),
        "n_prueba": len(X_test),
        "metricas": metricas,
        "reporte": reporte,
        "matriz": matriz,
        "importancias": importancias,
        "umbrales": umbrales,
    }


def predecir_envio(modelo, envio):
    """
    Predice un envio nuevo.
    envio: diccionario {variable: valor} con todas las VARIABLES.
    Regresa (prediccion 0/1, probabilidad de retraso).
    """
    faltantes = [v for v in config.VARIABLES if v not in envio]
    if faltantes:
        raise ValueError(f"Faltan variables: {faltantes}")

    fila = pd.DataFrame([{v: envio[v] for v in config.VARIABLES}])
    probabilidad = float(modelo.predict_proba(fila)[0, 1])
    return int(probabilidad >= 0.5), probabilidad
