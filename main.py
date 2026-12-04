# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# SISTEMA INTELIGENTE DE DISTRIBUCION - VERSION MODULAR
#
# main.py - Ejecuta las cinco actividades en orden, muestra los
# resultados en la terminal y guarda un resumen en JSON que
# despues usa la interfaz web (app.py).
#
# Uso:
#   python main.py
#   TOTAL_ENVIOS=50000 EJECUTAR_CNN=0 python main.py   (prueba rapida)
#   REENTRENAR=1 python main.py                         (forzar entrenamiento)
# ============================================================

import json
import os
import time

import pandas as pd

import config
import generacion_datos
import random_forest
import kmeans_envios
import verificacion

LINEA = "=" * 65


def titulo(texto):
    print("\n" + LINEA)
    print(texto)
    print(LINEA)


def guardar_resumen(resumen):
    with open(config.RUTA_RESUMEN, "w", encoding="utf-8") as archivo:
        json.dump(resumen, archivo, indent=2, ensure_ascii=False)


def main():
    pd.set_option("display.width", 140)
    pd.set_option("display.max_columns", 20)

    print(LINEA)
    print("SISTEMA INTELIGENTE DE LOGISTICA")
    print("LOGISTICA MEXICANA S.A. DE C.V.")
    print(LINEA)

    config.crear_carpetas()
    config.fijar_semillas()

    resumen = {"total_envios": config.TOTAL_ENVIOS, "tiempos_s": {}}
    inicio_total = time.time()

    # --------------------------------------------------------
    # ACTIVIDAD 1. GENERACION DE DATOS
    # --------------------------------------------------------
    titulo("ACTIVIDAD 1: GENERACION DE DATOS")
    inicio = time.time()

    datos = generacion_datos.generar_datos()
    info = generacion_datos.resumen_datos(datos)

    print("\nPRIMEROS REGISTROS:")
    print(info["primeros"])
    print("\nINFORMACION:")
    datos.info()
    print("\nRESUMEN:")
    print(info["descripcion"])
    print("\nDISTRIBUCION DE RETRASOS:")
    print(info["conteo_retrasos"])

    generacion_datos.guardar_csv(datos)
    info["descripcion"].to_csv(
        os.path.join(config.DIR_RESULTADOS, "resumen_estadistico.csv")
    )
    print("\nDATOS GENERADOS:", len(datos))

    resumen["datos"] = {
        "registros": len(datos),
        "nulos": info["nulos"],
        "a_tiempo": int(info["conteo_retrasos"].get(0, 0)),
        "con_retraso": int(info["conteo_retrasos"].get(1, 0)),
        "porcentaje_retrasos": info["porcentaje_retrasos"],
        "intercepto": generacion_datos.INTERCEPTO,
    }
    resumen["tiempos_s"]["generacion"] = round(time.time() - inicio, 1)

    # --------------------------------------------------------
    # CARGA MASIVA CON SPARK
    # --------------------------------------------------------
    if config.EJECUTAR_SPARK:
        titulo("CARGA MASIVA CON SPARK")
        inicio = time.time()

        # Importacion diferida: solo se requiere Java si se usa Spark.
        import carga_spark

        spark = carga_spark.cargar_en_spark()
        print("Registros leidos por Spark:", spark["total"])
        for clave in ("por_retraso", "por_trafico", "por_zona",
                      "por_dia", "por_distancia"):
            print(f"\n{clave.upper()}:")
            print(spark[clave].to_string(index=False))
            spark[clave].to_csv(
                os.path.join(config.DIR_RESULTADOS, f"spark_{clave}.csv"),
                index=False,
            )
        print(f"\nCSV: {spark['tamano_csv_mb']:.1f} MB | "
              f"Parquet: {spark['tamano_parquet_mb']:.1f} MB")

        resumen["spark"] = {
            "total": spark["total"],
            "tamano_csv_mb": round(spark["tamano_csv_mb"], 1),
            "tamano_parquet_mb": round(spark["tamano_parquet_mb"], 1),
        }
        resumen["tiempos_s"]["spark"] = round(time.time() - inicio, 1)

    # --------------------------------------------------------
    # ACTIVIDAD 2. RANDOM FOREST
    # --------------------------------------------------------
    titulo("ACTIVIDAD 2: RANDOM FOREST")
    inicio = time.time()

    rf = random_forest.entrenar_y_evaluar(datos)
    m = rf["metricas"]

    print("Entrenamiento:", rf["n_entrenamiento"])
    print("Prueba:", rf["n_prueba"])
    print("Modelo:", "entrenado y guardado" if rf["entrenado"]
          else "cargado de modelos/random_forest.joblib")
    print("\nRESULTADOS RANDOM FOREST")
    for nombre in ("accuracy", "precision", "recall", "f1", "roc_auc",
                   "accuracy_linea_base"):
        print(f"{nombre}: {m[nombre]:.4f}")
    print("\nREPORTE:")
    print(rf["reporte"].round(4))
    print("\nMATRIZ DE CONFUSION:")
    print(rf["matriz"])
    print("\nIMPORTANCIA DE VARIABLES:")
    print(rf["importancias"])
    print("\nANALISIS DE UMBRALES:")
    print(rf["umbrales"].round(4).to_string(index=False))

    resumen["random_forest"] = {
        "entrenado": rf["entrenado"],
        "n_entrenamiento": rf["n_entrenamiento"],
        "n_prueba": rf["n_prueba"],
        "parametros": {k: v for k, v in random_forest.PARAMETROS_RF.items()},
        "metricas": {k: float(v) for k, v in m.items()},
        "matriz": rf["matriz"].tolist(),
    }
    resumen["tiempos_s"]["random_forest"] = round(time.time() - inicio, 1)
    del rf  # libera memoria antes de K-Means y la CNN

    # --------------------------------------------------------
    # ACTIVIDAD 3. K-MEANS
    # --------------------------------------------------------
    titulo("ACTIVIDAD 3: K-MEANS")
    inicio = time.time()

    km = kmeans_envios.segmentar(datos)

    print("Modelo:", "entrenado y guardado" if km["entrenado"]
          else "cargado de modelos/kmeans.joblib")
    print("\nEVALUACION DEL NUMERO DE GRUPOS:")
    print(km["evaluacion"].round(4).to_string(index=False))
    print("\nCANTIDAD POR CLUSTER:")
    print(km["conteo"])
    print("\nPERFILES DE CLUSTERS:")
    print(km["perfil"].round(2))
    print("\nVARIANZA EXPLICADA POR PCA:",
          [round(v * 100, 1) for v in km["pca"]["varianza_explicada"]])

    resumen["kmeans"] = {
        "entrenado": km["entrenado"],
        "conteo": {str(k): int(v) for k, v in km["conteo"].items()},
        "varianza_pca": km["pca"]["varianza_explicada"],
        "variables_grafica": km["pca"]["variables_grafica"],
    }
    print("\nSEPARACION DE CENTROS (desv. estandar):")
    print(km["pca"]["separacion"].round(3).to_string())
    km["pca"]["separacion"].rename("separacion").to_csv(
        os.path.join(config.DIR_RESULTADOS, "kmeans_separacion_variables.csv")
    )
    km["pca"]["cargas"].to_csv(
        os.path.join(config.DIR_RESULTADOS, "kmeans_cargas_pca.csv")
    )
    resumen["tiempos_s"]["kmeans"] = round(time.time() - inicio, 1)

    # --------------------------------------------------------
    # ACTIVIDAD 4. CNN
    # --------------------------------------------------------
    if config.EJECUTAR_CNN:
        titulo("ACTIVIDAD 4: CNN")
        inicio = time.time()

        import cnn

        red = cnn.ejecutar_cnn()
        ev = red["evaluacion"]
        ind = red["individual"]

        print("Dispositivo:", red["dispositivo"])
        print("Modelo:", "entrenado y guardado" if red["entrenado"]
              else "cargado de modelos/cnn_logistica.pth")
        print("\nACCURACY CNN:", round(ev["accuracy"] * 100, 2), "%")
        print(f"Errores: {ev['errores_total']} de {ev['total']}")
        print(f"Seguridad promedio en aciertos: "
              f"{ev['seguridad_aciertos'] * 100:.1f} %")
        print(f"Seguridad promedio en errores: "
              f"{ev['seguridad_errores'] * 100:.1f} %")
        print("\nCONFUSIONES MAS FRECUENTES:")
        print(ev["confusiones"].head(5).to_string(index=False))
        print("\nPREDICCION CNN")
        print("Numero real:", ind["real"])
        print("Numero reconocido:", ind["predicho"])

        resumen["cnn"] = {
            "entrenado": red["entrenado"],
            "dispositivo": red["dispositivo"],
            "historial_perdida": red["historial"],
            "accuracy": ev["accuracy"],
            "errores_total": ev["errores_total"],
            "total": ev["total"],
            "seguridad_aciertos": ev["seguridad_aciertos"],
            "seguridad_errores": ev["seguridad_errores"],
        }
        resumen["tiempos_s"]["cnn"] = round(time.time() - inicio, 1)

    # --------------------------------------------------------
    # ACTIVIDAD 5. VERIFICACION
    # --------------------------------------------------------
    titulo("VERIFICACION GENERAL")

    ver = verificacion.verificar(datos)
    print("Total de registros:", ver["total_registros"])
    print("Columnas:", ver["columnas"])
    print("Valores nulos:", ver["valores_nulos"])
    print("Cantidad de clusters:", ver["clusters"])
    print("\nTODAS LAS VALIDACIONES FUERON CORRECTAS.")

    resumen["verificacion"] = ver
    resumen["tiempos_s"]["total"] = round(time.time() - inicio_total, 1)
    guardar_resumen(resumen)

    print(f"\nTiempo total: {resumen['tiempos_s']['total']} s")
    print("Resumen guardado en", config.RUTA_RESUMEN)
    print("\nPROYECTO FINALIZADO.")


if __name__ == "__main__":
    main()
