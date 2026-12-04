# Configuracion de pytest: las pruebas usan pocos datos y una carpeta
# temporal para no sobrescribir los datos ni los modelos reales.
# Las variables de entorno deben fijarse ANTES de importar config.

import os
import sys
import tempfile

DIR_PRUEBAS = tempfile.mkdtemp(prefix="logistica_pruebas_")

os.environ["DIR_SALIDA"] = DIR_PRUEBAS
os.environ["TOTAL_ENVIOS"] = "20000"
os.environ["REENTRENAR"] = "0"

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest  # noqa: E402

import config  # noqa: E402
import generacion_datos  # noqa: E402


@pytest.fixture(scope="session")
def datos():
    config.crear_carpetas()
    return generacion_datos.generar_datos()
