# ============================================================
# carga_spark.py - Carga masiva de envios con PySpark
#
# Lee el CSV generado en la actividad 1 con un esquema explicito,
# calcula resumenes agregados y guarda los datos en Parquet.
# ============================================================

import os

# Spark se ejecuta solo en este equipo: se fija la IP local
# para evitar que busque la interfaz de red.
os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")

import config

from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType,
    StructField,
    LongType,
    DoubleType,
)
from pyspark.sql.functions import col, avg, count, round, when


# Esquema explicito: evita que Spark recorra el archivo para
# adivinar los tipos (inferSchema) y garantiza tipos correctos.
ESQUEMA = StructType([
    StructField("distancia_km", DoubleType(), False),
    StructField("peso_kg", DoubleType(), False),
    StructField("trafico", LongType(), False),
    StructField("preparacion_horas", DoubleType(), False),
    StructField("paquetes", LongType(), False),
    StructField("experiencia_conductor", LongType(), False),
    StructField("antiguedad_vehiculo", LongType(), False),
    StructField("zona_destino", LongType(), False),
    StructField("dia_semana", LongType(), False),
    StructField("entrega_express", LongType(), False),
    StructField("requiere_firma", LongType(), False),
    StructField("retraso", LongType(), False),
])


def crear_sesion():
    """Sesion local ajustada a un equipo de 2 nucleos y 5 GB de RAM."""
    return (
        SparkSession.builder
        .appName("LogisticaMexicana")
        .master("local[*]")
        .config("spark.driver.memory", "1g")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def _porcentaje_retraso_por(df, columna):
    """Agrupa por una columna y calcula envios y % de retraso."""
    return (
        df.groupBy(columna)
        .agg(
            count("*").alias("envios"),
            round(avg(col("retraso")) * 100, 2).alias("porcentaje_retraso"),
        )
        .orderBy(columna)
        .toPandas()
    )


def _tamano_mb(ruta):
    """Tamano en MB de un archivo o de una carpeta (Parquet)."""
    if os.path.isfile(ruta):
        return os.path.getsize(ruta) / 1024 ** 2
    total = 0
    for raiz, _, archivos in os.walk(ruta):
        for nombre in archivos:
            total += os.path.getsize(os.path.join(raiz, nombre))
    return total / 1024 ** 2


def cargar_en_spark(ruta_csv=None, ruta_parquet=None):
    """
    Carga el CSV en Spark, calcula resumenes y guarda en Parquet.
    Regresa los resumenes como tablas de Pandas.
    """
    ruta_csv = config.RUTA_CSV if ruta_csv is None else ruta_csv
    ruta_parquet = config.RUTA_PARQUET if ruta_parquet is None else ruta_parquet

    spark = crear_sesion()
    spark.sparkContext.setLogLevel("ERROR")

    try:
        df = spark.read.csv(ruta_csv, header=True, schema=ESQUEMA)

        total = df.count()

        por_retraso = (
            df.groupBy("retraso").agg(count("*").alias("envios"))
            .orderBy("retraso").toPandas()
        )

        por_trafico = _porcentaje_retraso_por(df, "trafico")
        por_zona = _porcentaje_retraso_por(df, "zona_destino")
        por_dia = _porcentaje_retraso_por(df, "dia_semana")

        # Clasificacion de distancia con when(): corta, media y larga.
        por_distancia = _porcentaje_retraso_por(
            df.withColumn(
                "rango_distancia",
                when(col("distancia_km") < 500, "1. Corta (<500 km)")
                .when(col("distancia_km") < 1000, "2. Media (500-1000 km)")
                .otherwise("3. Larga (>=1000 km)"),
            ),
            "rango_distancia",
        )

        df.write.mode("overwrite").parquet(ruta_parquet)

        return {
            "total": int(total),
            "por_retraso": por_retraso,
            "por_trafico": por_trafico,
            "por_zona": por_zona,
            "por_dia": por_dia,
            "por_distancia": por_distancia,
            "tamano_csv_mb": _tamano_mb(ruta_csv),
            "tamano_parquet_mb": _tamano_mb(ruta_parquet),
        }
    finally:
        cerrar_sesion(spark)


def cerrar_sesion(spark):
    """
    Detiene Spark y termina su proceso de Java. spark.stop() por si
    solo deja viva la JVM (mas de 1 GB con el millon de envios)
    hasta que Python termina, y esa memoria hacia falta para
    entrenar el Random Forest en un equipo de 5 GB.
    """
    from pyspark import SparkContext

    puerta = spark.sparkContext._gateway
    spark.stop()
    proceso = getattr(puerta, "proc", None)
    puerta.shutdown()
    if proceso is not None:
        proceso.kill()
        proceso.wait()
    SparkContext._gateway = None
    SparkContext._jvm = None
