# ============================================================
# verificacion.py - ACTIVIDAD 5: Verificacion general
#
# Las cuatro validaciones del programa original.
# ============================================================

import config


def verificar(datos, total_esperado=None):
    """
    Comprueba la integridad de los resultados con assert.
    Si alguna condicion falla, se detiene con AssertionError.
    Regresa el detalle de cada validacion.
    """
    total_esperado = (
        config.TOTAL_ENVIOS if total_esperado is None else total_esperado
    )

    nulos = int(datos.isnull().sum().sum())
    grupos = int(datos["cluster"].nunique())

    assert len(datos) == total_esperado, (
        f"Se esperaban {total_esperado} registros y hay {len(datos)}"
    )
    assert nulos == 0, f"Hay {nulos} valores nulos"
    assert grupos == config.N_CLUSTERS, (
        f"Se esperaban {config.N_CLUSTERS} clusters y hay {grupos}"
    )
    assert datos[config.OBJETIVO].isin([0, 1]).all(), (
        "La variable retraso tiene valores distintos de 0 y 1"
    )

    return {
        "total_registros": len(datos),
        "columnas": list(datos.columns),
        "valores_nulos": nulos,
        "clusters": grupos,
        "validaciones": [
            f"Registros = {total_esperado:,}",
            "Sin valores nulos",
            f"K-Means formo {config.N_CLUSTERS} grupos",
            "retraso solo contiene 0 y 1",
        ],
    }
