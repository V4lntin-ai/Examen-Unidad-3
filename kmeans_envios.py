# ============================================================
# kmeans_envios.py - ACTIVIDAD 3: Aprendizaje no supervisado
#
# Segmenta los envios con K-Means, justifica el numero de grupos
# con el metodo del codo y la silueta, y grafica con PCA.
# ============================================================

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config

COLORES = ["#3b6ea5", "#d9822b", "#4a9d6e", "#b5476b", "#7a5ea8"]

RANGO_K = range(2, 9)
MUESTRA_EVALUACION = 20_000
MUESTRA_SILUETA = 5_000
MUESTRA_GRAFICA = 15_000


def obtener_modelos(X, ruta_modelo=None, ruta_escalador=None, reentrenar=None):
    """
    Carga el escalador y K-Means guardados o los entrena.
    Regresa (escalador, modelo, fue_entrenado).
    """
    ruta_modelo = config.RUTA_KMEANS if ruta_modelo is None else ruta_modelo
    ruta_escalador = (
        config.RUTA_ESCALADOR if ruta_escalador is None else ruta_escalador
    )
    reentrenar = config.REENTRENAR if reentrenar is None else reentrenar

    if (os.path.exists(ruta_modelo) and os.path.exists(ruta_escalador)
            and not reentrenar):
        escalador = joblib.load(ruta_escalador)
        modelo = joblib.load(ruta_modelo)
        mismas_variables = (
            list(getattr(escalador, "feature_names_in_", []))
            == config.VARIABLES_KMEANS
        )
        if mismas_variables and modelo.n_clusters == config.N_CLUSTERS:
            return escalador, modelo, False

    # La distancia (hasta 1500) pesaria mas que el trafico (1 a 10)
    # si no se estandariza: K-Means mide distancias euclidianas.
    escalador = StandardScaler().fit(X)
    modelo = KMeans(
        n_clusters=config.N_CLUSTERS, random_state=config.SEMILLA, n_init=10
    ).fit(escalador.transform(X))

    joblib.dump(escalador, ruta_escalador)
    joblib.dump(modelo, ruta_modelo)
    return escalador, modelo, True


def evaluar_numero_grupos(X_escalado):
    """Inercia (metodo del codo) y silueta para k = 2..8 en una muestra."""
    rng = np.random.default_rng(config.SEMILLA)
    n = min(MUESTRA_EVALUACION, len(X_escalado))
    muestra = X_escalado[rng.choice(len(X_escalado), n, replace=False)]

    filas = []
    for k in RANGO_K:
        modelo = KMeans(n_clusters=k, random_state=config.SEMILLA, n_init=10)
        etiquetas = modelo.fit_predict(muestra)
        silueta = silhouette_score(
            muestra, etiquetas,
            sample_size=min(MUESTRA_SILUETA, n),
            random_state=config.SEMILLA,
        )
        filas.append({"k": k, "inercia": modelo.inertia_, "silueta": silueta})
    return pd.DataFrame(filas)


def graficar_evaluacion(evaluacion, ruta):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(evaluacion["k"], evaluacion["inercia"], "o-", color=COLORES[0])
    ax1.set_title("Metodo del codo")
    ax1.set_xlabel("Numero de grupos (k)")
    ax1.set_ylabel("Inercia")
    ax1.grid(alpha=0.3)

    ax2.plot(evaluacion["k"], evaluacion["silueta"], "o-", color=COLORES[1])
    ax2.set_title("Coeficiente de silueta")
    ax2.set_xlabel("Numero de grupos (k)")
    ax2.set_ylabel("Silueta (mayor es mejor)")
    ax2.grid(alpha=0.3)

    for ax in (ax1, ax2):
        ax.axvline(config.N_CLUSTERS, ls="--", color="gray")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def variables_que_separan(modelo, cantidad=2):
    """
    Variables cuyos centros (estandarizados) estan mas alejados
    entre grupos: son las que realmente definen la segmentacion.
    """
    separacion = np.ptp(modelo.cluster_centers_, axis=0)
    orden = np.argsort(separacion)[::-1][:cantidad]
    return [config.VARIABLES_KMEANS[i] for i in orden], pd.Series(
        separacion, index=config.VARIABLES_KMEANS
    ).sort_values(ascending=False)


def _dispersar(valores, rng, variable):
    """Pequeno desplazamiento (jitter) para variables enteras, solo al dibujar."""
    if variable in ("trafico", "paquetes", "experiencia_conductor",
                    "antiguedad_vehiculo"):
        return valores + rng.uniform(-0.3, 0.3, len(valores))
    return valores


def graficar_segmentacion(datos, X_escalado, escalador, modelo, perfil, ruta):
    """
    Tres paneles: las dos variables que mas separan los grupos,
    la proyeccion PCA y el % de retrasos por grupo.
    """
    pca = PCA(n_components=2, random_state=config.SEMILLA).fit(X_escalado)
    (var_x, var_y), separacion = variables_que_separan(modelo)

    rng = np.random.default_rng(config.SEMILLA)
    n = min(MUESTRA_GRAFICA, len(datos))
    indices = rng.choice(len(datos), n, replace=False)
    muestra = datos.iloc[indices]
    grupos = muestra["cluster"].to_numpy()
    puntos_pca = pca.transform(X_escalado[indices])

    centros_orig = pd.DataFrame(
        escalador.inverse_transform(modelo.cluster_centers_),
        columns=config.VARIABLES_KMEANS,
    )
    centros_pca = pca.transform(modelo.cluster_centers_)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(19, 5.5), gridspec_kw={"width_ratios": [2, 2, 1.2]}
    )
    x = _dispersar(muestra[var_x].to_numpy(dtype=float), rng, var_x)
    y = _dispersar(muestra[var_y].to_numpy(dtype=float), rng, var_y)

    for g in range(config.N_CLUSTERS):
        mascara = grupos == g
        etiqueta = (f"Grupo {g} "
                    f"({perfil.loc[g, 'porcentaje_retrasos']:.1f} % retrasos)")
        ax1.scatter(x[mascara], y[mascara], s=6, alpha=0.35,
                    color=COLORES[g], label=etiqueta)
        ax1.scatter(centros_orig.loc[g, var_x], centros_orig.loc[g, var_y],
                    marker="X", s=240, color=COLORES[g],
                    edgecolor="black", linewidth=1.5)
        ax2.scatter(puntos_pca[mascara, 0], puntos_pca[mascara, 1], s=6,
                    alpha=0.35, color=COLORES[g])
        ax2.scatter(centros_pca[g, 0], centros_pca[g, 1], marker="X", s=240,
                    color=COLORES[g], edgecolor="black", linewidth=1.5)

    ax1.set_xlabel(var_x)
    ax1.set_ylabel(var_y)
    ax1.set_title("Variables que mas separan los grupos (X = centro)")
    ax1.legend(markerscale=3, loc="upper right", fontsize=8)
    ax1.grid(alpha=0.3)

    var = pca.explained_variance_ratio_ * 100
    ax2.set_xlabel(f"Componente principal 1 ({var[0]:.1f} % de varianza)")
    ax2.set_ylabel(f"Componente principal 2 ({var[1]:.1f} % de varianza)")
    ax2.set_title(f"Proyeccion PCA (explica {var.sum():.1f} % de la varianza)")
    ax2.grid(alpha=0.3)

    porcentajes = perfil["porcentaje_retrasos"]
    barras = ax3.bar(
        [f"Grupo {g}" for g in porcentajes.index], porcentajes,
        color=COLORES[: len(porcentajes)],
    )
    ax3.bar_label(barras, fmt="%.1f %%")
    ax3.set_ylim(0, 105)
    ax3.set_ylabel("% de envios con retraso")
    ax3.set_title("Retrasos por grupo")

    fig.suptitle("Segmentacion de envios con K-Means")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)

    return {
        "varianza_explicada": pca.explained_variance_ratio_.tolist(),
        "cargas": pd.DataFrame(
            pca.components_.T, index=config.VARIABLES_KMEANS,
            columns=["PC1", "PC2"],
        ),
        "separacion": separacion,
        "variables_grafica": [var_x, var_y],
    }


def segmentar(datos, guardar_segmentados=True):
    """
    Ejecuta la actividad 3 completa. Agrega la columna 'cluster'
    a 'datos' (como el original) y regresa los resultados.
    """
    X = datos[config.VARIABLES_KMEANS]
    escalador, modelo, entrenado = obtener_modelos(X)
    X_escalado = escalador.transform(X)

    datos["cluster"] = modelo.predict(X_escalado)

    conteo = datos["cluster"].value_counts().sort_index()

    perfil = datos.groupby("cluster")[
        config.VARIABLES_KMEANS + [config.OBJETIVO]
    ].mean()
    perfil["porcentaje_retrasos"] = perfil[config.OBJETIVO] * 100
    perfil.insert(0, "envios", conteo)

    centros = pd.DataFrame(
        escalador.inverse_transform(modelo.cluster_centers_),
        columns=config.VARIABLES_KMEANS,
    )

    evaluacion = evaluar_numero_grupos(X_escalado)

    graficar_evaluacion(
        evaluacion, os.path.join(config.DIR_RESULTADOS, "kmeans_codo_silueta.png")
    )
    pca = graficar_segmentacion(
        datos, X_escalado, escalador, modelo, perfil,
        os.path.join(config.DIR_RESULTADOS, "segmentacion_kmeans.png"),
    )

    perfil.to_csv(os.path.join(config.DIR_RESULTADOS, "perfil_clusters.csv"))
    evaluacion.to_csv(
        os.path.join(config.DIR_RESULTADOS, "kmeans_evaluacion_k.csv"),
        index=False,
    )
    if guardar_segmentados:
        datos.to_csv(
            os.path.join(config.DIR_RESULTADOS, "envios_segmentados.csv"),
            index=False,
        )

    return {
        "escalador": escalador,
        "modelo": modelo,
        "entrenado": entrenado,
        "conteo": conteo,
        "perfil": perfil,
        "centros": centros,
        "evaluacion": evaluacion,
        "pca": pca,
    }


def asignar_grupo(escalador, modelo, envio):
    """Asigna un envio nuevo (diccionario) a uno de los grupos."""
    fila = pd.DataFrame([{v: envio[v] for v in config.VARIABLES_KMEANS}])
    return int(modelo.predict(escalador.transform(fila))[0])
