# Pruebas automaticas del proyecto modular.
# Ejecutar con:  python -m pytest -v

import os

import numpy as np
import pandas as pd
import pytest
import torch

import config
import generacion_datos
import random_forest
import kmeans_envios
import verificacion
import cnn


# ------------------------------------------------------------
# Actividad 1: generacion de datos
# ------------------------------------------------------------

def test_datos_tienen_tamano_y_columnas(datos):
    assert len(datos) == config.TOTAL_ENVIOS
    assert list(datos.columns) == config.VARIABLES + [config.OBJETIVO]
    assert datos.isnull().sum().sum() == 0


def test_variables_respetan_sus_rangos(datos):
    for variable, d in config.DESCRIPCION_VARIABLES.items():
        if d["tipo"] == "opciones":
            assert set(datos[variable].unique()) <= set(d["opciones"])
        else:
            assert datos[variable].min() >= d["min"]
            assert datos[variable].max() <= d["max"]


def test_proporcion_de_retrasos_similar_al_original(datos):
    # El original produce 91.1 % de retrasos.
    assert 0.89 < datos[config.OBJETIVO].mean() < 0.93


def test_generacion_reproducible():
    a = generacion_datos.generar_datos(total=1000)
    b = generacion_datos.generar_datos(total=1000)
    pd.testing.assert_frame_equal(a, b)


def test_variables_originales_identicas_al_programa_original():
    # Mismo generador y orden que p28examenunidad3.py
    np.random.seed(config.SEMILLA)
    distancia = np.random.uniform(1, 1500, 1000)
    peso = np.random.uniform(0.1, 40, 1000)
    datos = generacion_datos.generar_datos(total=1000)
    np.testing.assert_array_equal(datos["distancia_km"], distancia)
    np.testing.assert_array_equal(datos["peso_kg"], peso)


def test_puntuacion_aumenta_con_el_riesgo():
    base = {v: [config.DESCRIPCION_VARIABLES[v]["defecto"]]
            for v in config.VARIABLES}
    riesgoso = dict(base, distancia_km=[1400.0], trafico=[10])
    experto = dict(base, experiencia_conductor=[30])
    p_base = generacion_datos.calcular_puntuacion(pd.DataFrame(base))[0]
    assert generacion_datos.calcular_puntuacion(pd.DataFrame(riesgoso))[0] > p_base
    assert generacion_datos.calcular_puntuacion(pd.DataFrame(experto))[0] < p_base


# ------------------------------------------------------------
# Actividad 2: Random Forest
# ------------------------------------------------------------

@pytest.fixture(scope="module")
def resultado_rf(datos):
    return random_forest.entrenar_y_evaluar(datos)


def test_random_forest_supera_la_linea_base(resultado_rf):
    m = resultado_rf["metricas"]
    assert m["roc_auc"] > 0.85
    for clave in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert 0 <= m[clave] <= 1
    # Detecta la mayoria de envios a tiempo (la clase minoritaria).
    matriz = resultado_rf["matriz"]
    assert matriz[0, 0] / matriz[0].sum() > 0.6


def test_random_forest_conserva_hiperparametros(resultado_rf):
    modelo = resultado_rf["modelo"]
    assert modelo.n_estimators == 100
    assert modelo.max_depth == 18
    assert modelo.class_weight == "balanced"


def test_importancias_cubren_todas_las_variables(resultado_rf):
    imp = resultado_rf["importancias"]
    assert set(imp["variable"]) == set(config.VARIABLES)
    assert imp["importancia"].sum() == pytest.approx(1.0)


def test_modelo_guardado_se_reutiliza(datos, resultado_rf):
    X_train, _, y_train, _ = random_forest.dividir_datos(datos)
    _, entrenado = random_forest.obtener_modelo(X_train, y_train)
    assert entrenado is False


def test_prediccion_de_envio_nuevo(resultado_rf):
    modelo = resultado_rf["modelo"]
    facil = {v: config.DESCRIPCION_VARIABLES[v]["defecto"]
             for v in config.VARIABLES}
    facil.update(distancia_km=20.0, trafico=1, preparacion_horas=0.5,
                 paquetes=1)
    dificil = dict(facil, distancia_km=1450.0, trafico=10,
                   preparacion_horas=11.0, paquetes=20)

    pred_f, prob_f = random_forest.predecir_envio(modelo, facil)
    pred_d, prob_d = random_forest.predecir_envio(modelo, dificil)
    assert 0 <= prob_f <= 1 and 0 <= prob_d <= 1
    assert pred_f == 0 and pred_d == 1
    assert prob_d > prob_f


def test_prediccion_rechaza_envio_incompleto(resultado_rf):
    with pytest.raises(ValueError):
        random_forest.predecir_envio(resultado_rf["modelo"], {"distancia_km": 5})


# ------------------------------------------------------------
# Actividad 3: K-Means
# ------------------------------------------------------------

@pytest.fixture(scope="module")
def resultado_km(datos):
    return kmeans_envios.segmentar(datos, guardar_segmentados=False)


def test_kmeans_forma_tres_grupos(datos, resultado_km):
    assert datos["cluster"].nunique() == config.N_CLUSTERS
    assert resultado_km["conteo"].sum() == len(datos)


def test_kmeans_evalua_varios_k(resultado_km):
    ev = resultado_km["evaluacion"]
    assert list(ev["k"]) == list(kmeans_envios.RANGO_K)
    # La inercia siempre baja al aumentar k.
    assert ev["inercia"].is_monotonic_decreasing


def test_asignar_grupo_a_envio_nuevo(resultado_km):
    envio = {v: config.DESCRIPCION_VARIABLES[v]["defecto"]
             for v in config.VARIABLES}
    grupo = kmeans_envios.asignar_grupo(
        resultado_km["escalador"], resultado_km["modelo"], envio
    )
    assert grupo in range(config.N_CLUSTERS)


def test_graficas_generadas(resultado_rf, resultado_km):
    for nombre in ("matriz_confusion.png", "curva_roc.png",
                   "importancia_variables.png", "segmentacion_kmeans.png",
                   "kmeans_codo_silueta.png"):
        assert os.path.exists(os.path.join(config.DIR_RESULTADOS, nombre))


# ------------------------------------------------------------
# Actividad 4: CNN (sin entrenar, para que la prueba sea rapida)
# ------------------------------------------------------------

def test_cnn_produce_diez_salidas():
    red = cnn.RedCNN()
    salida = red(torch.zeros(4, 1, 28, 28))
    assert salida.shape == (4, 10)


def test_predecir_imagen_regresa_probabilidades():
    torch.manual_seed(0)
    red = cnn.RedCNN()
    falso = [(torch.randn(1, 28, 28), 7) for _ in range(3)]
    res = cnn.predecir_imagen(red, falso, 2, torch.device("cpu"))
    assert res["real"] == 7
    assert res["probabilidades"].sum() == pytest.approx(1.0, abs=1e-5)
    assert res["seguridad"] == pytest.approx(res["probabilidades"].max())
    with pytest.raises(IndexError):
        cnn.predecir_imagen(red, falso, 3, torch.device("cpu"))


# ------------------------------------------------------------
# Actividad 5: verificacion
# ------------------------------------------------------------

def test_verificacion_aprueba_datos_correctos(datos, resultado_km):
    resultado = verificacion.verificar(datos)
    assert resultado["clusters"] == config.N_CLUSTERS


def test_verificacion_detecta_errores(datos, resultado_km):
    con_nulo = datos.copy()
    con_nulo.loc[0, "peso_kg"] = np.nan
    with pytest.raises(AssertionError):
        verificacion.verificar(con_nulo)

    mal_objetivo = datos.copy()
    mal_objetivo.loc[0, config.OBJETIVO] = 2
    with pytest.raises(AssertionError):
        verificacion.verificar(mal_objetivo)

    with pytest.raises(AssertionError):
        verificacion.verificar(datos.head(10))
