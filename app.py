# ============================================================
# LOGISTICA MEXICANA S.A. DE C.V.
# app.py - Interfaz web con Streamlit
#
# Muestra los resultados que genero main.py y permite:
#   - probar envios nuevos con el Random Forest y K-Means
#   - elegir cualquier imagen de prueba para la CNN
#
# El tema (colores, tipografia, bordes) esta en .streamlit/config.toml
# y los ajustes de diseno adicionales en la constante ESTILOS.
#
# Uso:
#   python main.py          (una vez, genera modelos y resultados)
#   streamlit run app.py    (abre http://localhost:8501)
# ============================================================

import html
import json
import os

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import config
import random_forest
import kmeans_envios

st.set_page_config(
    page_title="Sistema inteligente de distribución",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ------------------------------------------------------------
# Estilos
# ------------------------------------------------------------

ESTILOS = """
<style>
:root {
    --primario: #1F5FAD;
    --texto: #1A2433;
    --texto-suave: #556070;
    --borde: #DCE2EA;
    --superficie: #FFFFFF;
    --fondo: #F5F7FA;
    --exito: #067647;
    --exito-fondo: #ECFDF3;
    --alerta: #B42318;
    --alerta-fondo: #FEF3F2;
    --aviso: #93370D;
    --aviso-fondo: #FFFAEB;
}

/* Ancho de lectura comodo y margenes consistentes */
[data-testid="stMainBlockContainer"], .block-container {
    max-width: 1240px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* Encabezado */
.encabezado { padding: 0.25rem 0 1.25rem 0; }
.encabezado .empresa {
    font-size: 0.8rem; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--primario); margin: 0;
}
.encabezado h1 {
    font-size: 1.9rem; line-height: 1.2; margin: 0.35rem 0 0.4rem 0;
    padding: 0; color: var(--texto);
}
.encabezado p { color: var(--texto-suave); margin: 0; max-width: 62ch; }

/* Indicadores */
.indicadores {
    display: grid; gap: 0.9rem; margin: 0.5rem 0 1.5rem 0;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
}
.indicador {
    background: var(--superficie); border: 1px solid var(--borde);
    border-radius: 0.6rem; padding: 0.95rem 1.1rem;
}
.indicador .etiqueta {
    font-size: 0.8rem; color: var(--texto-suave); font-weight: 500;
}
.indicador .valor {
    font-size: 1.55rem; font-weight: 700; color: var(--texto);
    margin-top: 0.15rem; font-variant-numeric: tabular-nums;
}
.indicador .detalle { font-size: 0.78rem; color: var(--texto-suave); }

/* Titulos de seccion */
.seccion { margin: 0.75rem 0 0.75rem 0; }
.seccion h3 { font-size: 1.2rem; margin: 0; padding: 0; }
.seccion p { color: var(--texto-suave); margin: 0.3rem 0 0 0; max-width: 75ch; }
.subtitulo {
    font-size: 0.75rem; font-weight: 600; letter-spacing: 0.06em;
    text-transform: uppercase; color: var(--texto-suave);
    margin: 0.4rem 0 0.2rem 0;
}

/* Pestanas */
.stTabs [role="tablist"] {
    gap: 0.25rem; border-bottom: 1px solid var(--borde);
    overflow-x: auto;
}
.stTabs [role="tab"] {
    padding: 0.6rem 0.9rem; white-space: nowrap;
}
.stTabs [role="tab"] p { font-size: 0.95rem; font-weight: 500; }
.stTabs [role="tab"][aria-selected="true"] p { font-weight: 600; }
.stTabs [role="tabpanel"] { padding-top: 1.25rem; }

/* Superficies blancas para formularios y contenedores con borde */
[data-testid="stForm"],
[class*="st-key-tarjeta"] {
    background: var(--superficie);
}

/* Texto de ayuda pegado a su campo */
[data-testid="stForm"] [data-testid="stElementContainer"]:has([data-testid="stCaptionContainer"]) {
    margin-top: -0.7rem;
}

/* Insignias de estado (texto + color, no solo color) */
.insignia {
    display: inline-block; font-weight: 600; font-size: 0.9rem;
    padding: 0.3rem 0.75rem; border-radius: 999px;
}
.insignia.exito { color: var(--exito); background: var(--exito-fondo); }
.insignia.alerta { color: var(--alerta); background: var(--alerta-fondo); }
.insignia.aviso { color: var(--aviso); background: var(--aviso-fondo); }

/* Resultado de la prediccion */
.resultado .cifra {
    font-size: 2.6rem; font-weight: 700; line-height: 1.1;
    color: var(--texto); font-variant-numeric: tabular-nums;
    margin: 0.75rem 0 0.1rem 0;
}
.resultado .leyenda { color: var(--texto-suave); font-size: 0.85rem; }
.resultado dl { margin: 1rem 0 0 0; }
.resultado dt {
    font-size: 0.78rem; color: var(--texto-suave); font-weight: 500;
}
.resultado dd {
    margin: 0.1rem 0 0.7rem 0; font-weight: 500; color: var(--texto);
}

/* Panel de resultado fijo mientras se recorre el formulario */
@media (min-width: 641px) {
    [data-testid="stColumn"]:has(.st-key-tarjeta_resultado) {
        position: sticky; top: 1rem; align-self: flex-start;
    }
}
.vacio { color: var(--texto-suave); padding: 1.5rem 0.25rem; }

/* Nota informativa */
.nota {
    border-left: 3px solid var(--primario); background: #EEF4FB;
    padding: 0.75rem 1rem; border-radius: 0 0.4rem 0.4rem 0;
    color: var(--texto); margin: 0.5rem 0 1rem 0; font-size: 0.92rem;
}

/* Lista de verificacion */
.verificacion { list-style: none; padding: 0; margin: 0; }
.verificacion li {
    display: flex; justify-content: space-between; align-items: center;
    gap: 1rem; background: var(--superficie);
    border: 1px solid var(--borde); border-radius: 0.5rem;
    padding: 0.8rem 1rem; margin-bottom: 0.6rem;
}

/* Imagenes de resultados */
[data-testid="stImage"] img { border-radius: 0.4rem; }
[data-testid="stCaptionContainer"] { color: var(--texto-suave); }

/* Pantallas pequenas */
@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"], .block-container {
        padding-left: 1rem; padding-right: 1rem; padding-top: 1rem;
    }
    .encabezado h1 { font-size: 1.45rem; }
    .indicadores { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.6rem; }
    .indicador { padding: 0.75rem 0.85rem; }
    .indicador .valor { font-size: 1.2rem; }
    .resultado .cifra { font-size: 2.1rem; }
}
</style>
"""

st.markdown(ESTILOS, unsafe_allow_html=True)


# ------------------------------------------------------------
# Componentes de presentacion
# ------------------------------------------------------------

def esc(texto):
    return html.escape(str(texto))


def encabezado_seccion(titulo, descripcion=None):
    texto = f"<p>{esc(descripcion)}</p>" if descripcion else ""
    st.markdown(
        f'<div class="seccion"><h3>{esc(titulo)}</h3>{texto}</div>',
        unsafe_allow_html=True,
    )


def subtitulo(texto):
    st.markdown(f'<p class="subtitulo">{esc(texto)}</p>',
                unsafe_allow_html=True)


def indicadores(lista):
    """lista de tuplas (etiqueta, valor, detalle opcional)."""
    tarjetas = []
    for elemento in lista:
        etiqueta, valor = elemento[0], elemento[1]
        detalle = elemento[2] if len(elemento) > 2 else ""
        tarjetas.append(
            '<div class="indicador">'
            f'<div class="etiqueta">{esc(etiqueta)}</div>'
            f'<div class="valor">{esc(valor)}</div>'
            + (f'<div class="detalle">{esc(detalle)}</div>' if detalle else "")
            + "</div>"
        )
    st.markdown(f'<div class="indicadores">{"".join(tarjetas)}</div>',
                unsafe_allow_html=True)


def nota(texto):
    st.markdown(f'<div class="nota">{esc(texto)}</div>',
                unsafe_allow_html=True)


def insignia(texto, tipo):
    return f'<span class="insignia {tipo}">{esc(texto)}</span>'


def ruta_resultado(nombre):
    return os.path.join(config.DIR_RESULTADOS, nombre)


def figura(nombre, pie):
    ruta = ruta_resultado(nombre)
    if os.path.exists(ruta):
        with st.container(border=True, key=f"tarjeta_{nombre.split('.')[0]}"):
            st.image(ruta, width="stretch")
            st.caption(pie)


def grafica_barras(df, x, y, titulo_x, titulo_y, formato_y=".0f",
                   dominio_y=None, alto=260, resaltar=None):
    """
    Barras con el orden de los datos, etiquetas horizontales y fondo
    transparente. 'resaltar' colorea una sola categoria.
    """
    color = alt.value("#1F5FAD")
    if resaltar is not None:
        color = alt.condition(alt.datum[x] == resaltar,
                              alt.value("#1F5FAD"), alt.value("#AFC3DC"))
    escala = alt.Scale(domain=dominio_y) if dominio_y else alt.Undefined
    grafica = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X(f"{x}:N", sort=None, title=titulo_x,
                    axis=alt.Axis(labelAngle=0, labelLimit=160)),
            y=alt.Y(f"{y}:Q", title=titulo_y, scale=escala,
                    axis=alt.Axis(format=formato_y)),
            color=color,
            tooltip=[alt.Tooltip(f"{x}:N", title=titulo_x),
                     alt.Tooltip(f"{y}:Q", title=titulo_y, format=".2f")],
        )
        .properties(height=alto, background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(grid=True, gridColor="#E6EAF0", domainColor="#C5CDD8",
                        labelColor="#556070", titleColor="#556070",
                        labelFontSize=12, titleFontSize=12,
                        titleFontWeight=500)
    )
    st.altair_chart(grafica, width="stretch")


def pct(valor, decimales=1):
    return f"{valor * 100:.{decimales}f} %"


def miles(valor):
    return f"{int(valor):,}"


# ------------------------------------------------------------
# Carga de resultados y modelos (una sola vez por sesion)
# ------------------------------------------------------------

@st.cache_data
def cargar_resumen():
    with open(config.RUTA_RESUMEN, encoding="utf-8") as archivo:
        return json.load(archivo)


@st.cache_data
def cargar_csv(nombre, **kwargs):
    ruta = ruta_resultado(nombre)
    return pd.read_csv(ruta, **kwargs) if os.path.exists(ruta) else None


@st.cache_resource(show_spinner="Cargando el modelo Random Forest...")
def cargar_random_forest():
    return joblib.load(config.RUTA_RF)


@st.cache_resource(show_spinner="Cargando el modelo K-Means...")
def cargar_kmeans():
    return joblib.load(config.RUTA_ESCALADOR), joblib.load(config.RUTA_KMEANS)


@st.cache_resource(show_spinner="Cargando la red neuronal y MNIST...")
def cargar_cnn():
    import cnn
    dispositivo = cnn.obtener_dispositivo()
    _, prueba = cnn.cargar_mnist()
    modelo, _, _ = cnn.obtener_modelo(None, dispositivo, reentrenar=False)
    return cnn, modelo, prueba, dispositivo


def etiqueta_variable(variable):
    return config.DESCRIPCION_VARIABLES.get(variable, {}).get(
        "etiqueta", variable)


@st.cache_data
def describir_grupos():
    """
    Describe cada grupo con las dos variables que mas lo separan,
    comparando su promedio con el promedio general.
    """
    perfil = cargar_csv("perfil_clusters.csv", index_col=0)
    separacion = cargar_csv("kmeans_separacion_variables.csv", index_col=0)
    variables = list(separacion.index[:2])
    pesos = perfil["envios"] / perfil["envios"].sum()

    descripciones = {}
    for grupo, fila in perfil.iterrows():
        partes = []
        for v in variables:
            general = (perfil[v] * pesos).sum()
            nivel = "alta" if fila[v] > general * 1.15 else (
                "baja" if fila[v] < general * 0.85 else "media")
            nombre = etiqueta_variable(v).split(" (")[0].lower()
            partes.append(f"{nombre} {nivel} ({fila[v]:.1f})")
        descripciones[int(grupo)] = " · ".join(partes).capitalize()
    return descripciones


# ------------------------------------------------------------
# Comprobacion inicial
# ------------------------------------------------------------

if not (os.path.exists(config.RUTA_RESUMEN) and os.path.exists(config.RUTA_RF)):
    st.error(
        "No se encontraron resultados. Ejecuta primero `python main.py` "
        "para generar los datos y entrenar los modelos."
    )
    st.stop()

resumen = cargar_resumen()
datos_r = resumen["datos"]
rf_r = resumen["random_forest"]
hay_cnn = "cnn" in resumen and os.path.exists(config.RUTA_CNN)

# ------------------------------------------------------------
# Encabezado e indicadores principales
# ------------------------------------------------------------

st.markdown(
    '<header class="encabezado">'
    '<p class="empresa">Logística Mexicana S.A. de C.V.</p>'
    "<h1>Sistema inteligente de distribución</h1>"
    "<p>Predicción de retrasos, segmentación de envíos y reconocimiento "
    "de dígitos a partir de un millón de envíos simulados.</p>"
    "</header>",
    unsafe_allow_html=True,
)

indicadores([
    ("Envíos analizados", miles(datos_r["registros"])),
    ("Envíos con retraso", f"{datos_r['porcentaje_retrasos']:.1f} %",
     f"{miles(datos_r['con_retraso'])} envíos"),
    ("Accuracy Random Forest", pct(rf_r["metricas"]["accuracy"]),
     f"ROC-AUC {rf_r['metricas']['roc_auc']:.3f}"),
    ("Accuracy red neuronal",
     pct(resumen["cnn"]["accuracy"], 2) if hay_cnn else "No ejecutada",
     "10,000 imágenes de prueba" if hay_cnn else ""),
])

pestanas = st.tabs([
    "Probar un envío",
    "Datos",
    "Random Forest",
    "K-Means",
    "Red neuronal",
    "Verificación",
])

# ------------------------------------------------------------
# PROBAR UN ENVIO NUEVO
# ------------------------------------------------------------

CAMPOS = {v: f"campo_{v}" for v in config.VARIABLES}


def asignar_valores(valores):
    for variable, valor in valores.items():
        st.session_state[CAMPOS[variable]] = valor


# Valores iniciales una sola vez; despues el formulario los conserva.
if "valores_iniciados" not in st.session_state:
    asignar_valores({v: d["defecto"]
                     for v, d in config.DESCRIPCION_VARIABLES.items()})
    st.session_state.valores_iniciados = True
    st.session_state.historial = []
    st.session_state.ultimo_resultado = None


def campo(variable):
    """Dibuja el control adecuado para una variable del formulario."""
    d = config.DESCRIPCION_VARIABLES[variable]
    if d["tipo"] == "opciones":
        st.selectbox(d["etiqueta"], list(d["opciones"]),
                     format_func=lambda k, o=d["opciones"]: o[k],
                     key=CAMPOS[variable])
    elif d["tipo"] == "int":
        st.number_input(d["etiqueta"], min_value=d["min"],
                        max_value=d["max"], step=1, key=CAMPOS[variable])
    else:
        st.number_input(d["etiqueta"], min_value=d["min"],
                        max_value=d["max"], step=0.5, format="%.1f",
                        key=CAMPOS[variable])
    if d.get("ayuda"):
        st.caption(d["ayuda"])


def nivel_riesgo(probabilidad):
    if probabilidad >= 0.7:
        return "Riesgo alto", "alerta"
    if probabilidad >= 0.3:
        return "Riesgo moderado", "aviso"
    return "Riesgo bajo", "exito"


with pestanas[0]:
    encabezado_seccion(
        "Probar un envío nuevo",
        "Captura las características del envío. El Random Forest estima la "
        "probabilidad de que llegue con retraso y K-Means indica a qué grupo "
        "de envíos se parece.",
    )

    col_formulario, col_resultado = st.columns([3, 2], gap="large")

    with col_formulario:
        e1, e2, e3 = st.columns(3)
        if e1.button("Ejemplo de bajo riesgo", width="stretch"):
            asignar_valores(config.ENVIOS_EJEMPLO["Bajo riesgo"])
        if e2.button("Ejemplo de alto riesgo", width="stretch"):
            asignar_valores(config.ENVIOS_EJEMPLO["Alto riesgo"])
        if e3.button("Restablecer valores", width="stretch"):
            asignar_valores({v: d["defecto"]
                             for v, d in config.DESCRIPCION_VARIABLES.items()})

        with st.form("formulario_envio", border=True):
            for seccion in ("Ruta", "Pedido", "Operación"):
                subtitulo(seccion)
                variables = [v for v, d in config.DESCRIPCION_VARIABLES.items()
                             if d["seccion"] == seccion]
                columnas = st.columns(2)
                for i, variable in enumerate(variables):
                    with columnas[i % 2]:
                        campo(variable)
            enviado = st.form_submit_button(
                "Calcular predicción", type="primary", width="stretch")

    if enviado:
        envio = {v: st.session_state[CAMPOS[v]] for v in config.VARIABLES}
        modelo_rf = cargar_random_forest()
        escalador, modelo_km = cargar_kmeans()
        prediccion, probabilidad = random_forest.predecir_envio(modelo_rf, envio)
        grupo = kmeans_envios.asignar_grupo(escalador, modelo_km, envio)
        st.session_state.ultimo_resultado = {
            "prediccion": prediccion, "probabilidad": probabilidad,
            "grupo": grupo,
        }

        fila = {}
        for v in config.VARIABLES:
            d = config.DESCRIPCION_VARIABLES[v]
            fila[d["etiqueta"]] = (d["opciones"][envio[v]]
                                   if d["tipo"] == "opciones" else envio[v])
        fila["Probabilidad de retraso (%)"] = round(probabilidad * 100, 1)
        fila["Predicción"] = "Con retraso" if prediccion else "A tiempo"
        fila["Grupo"] = grupo
        st.session_state.historial.insert(0, fila)

    with col_resultado:
        with st.container(border=True, key="tarjeta_resultado"):
            subtitulo("Resultado")
            res = st.session_state.ultimo_resultado
            if res is None:
                st.markdown(
                    '<p class="vacio">Captura los datos del envío o carga un '
                    "ejemplo y presiona <strong>Calcular predicción</strong>."
                    "</p>",
                    unsafe_allow_html=True,
                )
            else:
                perfil = cargar_csv("perfil_clusters.csv", index_col=0)
                retraso_grupo = perfil.loc[res["grupo"], "porcentaje_retrasos"]
                riesgo, tipo = nivel_riesgo(res["probabilidad"])
                veredicto = ("Llegaría con retraso" if res["prediccion"]
                             else "Llegaría a tiempo")
                st.markdown(
                    '<div class="resultado">'
                    + insignia(veredicto,
                               "alerta" if res["prediccion"] else "exito")
                    + f'<div class="cifra">{res["probabilidad"] * 100:.1f} %'
                    "</div>"
                    '<div class="leyenda">Probabilidad de retraso '
                    f"({esc(riesgo.lower())})</div>"
                    "</div>",
                    unsafe_allow_html=True,
                )
                st.progress(res["probabilidad"])
                st.markdown(
                    '<div class="resultado"><dl>'
                    "<dt>Cómo se calcula</dt>"
                    "<dd>Promedio de la probabilidad de retraso que estima "
                    "cada uno de los 100 árboles del modelo. A partir de "
                    "50 % se considera retraso.</dd>"
                    "<dt>Grupo de envíos</dt>"
                    f"<dd>Grupo {res['grupo']}: "
                    f"{esc(describir_grupos()[res['grupo']])}</dd>"
                    "<dt>Retrasos históricos del grupo</dt>"
                    f"<dd>{retraso_grupo:.1f} % de sus envíos</dd>"
                    "</dl></div>",
                    unsafe_allow_html=True,
                )

    if st.session_state.historial:
        st.divider()
        encabezado_seccion(
            "Envíos evaluados en esta sesión",
            "El más reciente aparece primero. Puedes descargar la tabla en "
            "formato CSV.",
        )
        historial = pd.DataFrame(st.session_state.historial)
        st.dataframe(historial, width="stretch", hide_index=True)
        b1, b2, _ = st.columns([1, 1, 3])
        b1.download_button(
            "Descargar CSV", historial.to_csv(index=False).encode("utf-8"),
            "envios_evaluados.csv", "text/csv", width="stretch",
        )
        if b2.button("Limpiar historial", width="stretch"):
            st.session_state.historial = []
            st.session_state.ultimo_resultado = None
            st.rerun()

# ------------------------------------------------------------
# DATOS Y SPARK
# ------------------------------------------------------------

NOMBRES_ZONA = config.DESCRIPCION_VARIABLES["zona_destino"]["opciones"]
NOMBRES_DIA = config.DESCRIPCION_VARIABLES["dia_semana"]["opciones"]

with pestanas[1]:
    encabezado_seccion(
        "Generación de datos",
        "Cada envío simulado combina 5 variables del programa original y 6 "
        "nuevas. Una puntuación de riesgo, convertida en probabilidad con la "
        "función sigmoide, determina si el envío llega con retraso.",
    )
    indicadores([
        ("Envíos a tiempo", miles(datos_r["a_tiempo"])),
        ("Envíos con retraso", miles(datos_r["con_retraso"])),
        ("Valores nulos", miles(datos_r["nulos"])),
    ])
    with st.expander("Ver resumen estadístico de las variables"):
        st.dataframe(cargar_csv("resumen_estadistico.csv", index_col=0)
                     .round(2), width="stretch")

    if "spark" in resumen:
        st.divider()
        encabezado_seccion(
            "Carga masiva con Spark",
            "El archivo CSV se lee con PySpark usando un esquema explícito, se "
            "resume con agregaciones y se guarda en formato Parquet.",
        )
        sp = resumen["spark"]
        indicadores([
            ("Registros leídos por Spark", miles(sp["total"])),
            ("Tamaño en CSV", f"{sp['tamano_csv_mb']} MB"),
            ("Tamaño en Parquet", f"{sp['tamano_parquet_mb']} MB",
             f"{(1 - sp['tamano_parquet_mb'] / sp['tamano_csv_mb']) * 100:.0f}"
             " % menos espacio"),
        ])

        g1, g2 = st.columns(2, gap="large")
        with g1:
            with st.container(border=True, key="tarjeta_2"):
                subtitulo("Retraso por nivel de tráfico (%)")
                t = cargar_csv("spark_por_trafico.csv")
                grafica_barras(t, "trafico", "porcentaje_retraso",
                               "Nivel de tráfico", "% con retraso",
                               dominio_y=[0, 100])
        with g2:
            with st.container(border=True, key="tarjeta_3"):
                subtitulo("Retraso por distancia (%)")
                d = cargar_csv("spark_por_distancia.csv")
                d["rango_distancia"] = ["Menos de 500 km", "500 a 1,000 km",
                                        "1,000 km o más"]
                grafica_barras(d, "rango_distancia", "porcentaje_retraso",
                               "Rango de distancia", "% con retraso",
                               dominio_y=[0, 100])

        g3, g4 = st.columns(2, gap="large")
        columnas_tabla = {
            "envios": st.column_config.NumberColumn("Envíos", format="localized"),
            "porcentaje_retraso": st.column_config.NumberColumn(
                "Con retraso (%)", format="%.2f"),
        }
        with g3:
            subtitulo("Por zona de destino")
            z = cargar_csv("spark_por_zona.csv")
            z["zona_destino"] = z["zona_destino"].map(NOMBRES_ZONA)
            st.dataframe(z.rename(columns={"zona_destino": "Zona"}),
                         hide_index=True, width="stretch",
                         column_config=columnas_tabla)
        with g4:
            subtitulo("Por día de salida")
            dd = cargar_csv("spark_por_dia.csv")
            dd["dia_semana"] = dd["dia_semana"].map(NOMBRES_DIA)
            st.dataframe(dd.rename(columns={"dia_semana": "Día"}),
                         hide_index=True, width="stretch",
                         column_config=columnas_tabla)

# ------------------------------------------------------------
# RANDOM FOREST
# ------------------------------------------------------------

with pestanas[2]:
    m = rf_r["metricas"]
    encabezado_seccion(
        "Predicción de retrasos con Random Forest",
        f"Modelo de 100 árboles entrenado con {miles(rf_r['n_entrenamiento'])} "
        f"envíos y evaluado con {miles(rf_r['n_prueba'])}.",
    )
    indicadores([
        ("Accuracy", f"{m['accuracy']:.4f}"),
        ("Precision", f"{m['precision']:.4f}"),
        ("Recall", f"{m['recall']:.4f}"),
        ("F1-score", f"{m['f1']:.4f}"),
        ("ROC-AUC", f"{m['roc_auc']:.4f}"),
    ])
    nota(
        f"Un modelo que siempre respondiera \"retraso\" obtendría "
        f"{m['accuracy_linea_base']:.4f} de accuracy, porque 9 de cada 10 "
        "envíos se retrasan. Por eso también se revisan el recall de cada "
        "clase y el ROC-AUC."
    )

    g1, g2 = st.columns(2, gap="large")
    with g1:
        figura("matriz_confusion.png",
               f"Matriz de confusión con {miles(rf_r['n_prueba'])} envíos "
               "de prueba.")
    with g2:
        figura("curva_roc.png",
               "Curva ROC: qué tan bien separa el modelo ambas clases.")

    g3, g4 = st.columns(2, gap="large")
    with g3:
        figura("importancia_variables.png",
               "Importancia de cada variable en las decisiones del modelo.")
    with g4:
        with st.container(border=True, key="tarjeta_4"):
            subtitulo("Efecto del umbral de decisión")
            u = cargar_csv("analisis_umbrales.csv")
            st.dataframe(
                u, hide_index=True, width="stretch",
                column_config={
                    "umbral": st.column_config.NumberColumn(
                        "Umbral", format="%.1f"),
                    "accuracy": st.column_config.NumberColumn(
                        "Accuracy", format="%.3f"),
                    "recall_retraso": st.column_config.NumberColumn(
                        "Recall retraso", format="%.3f"),
                    "recall_a_tiempo": st.column_config.NumberColumn(
                        "Recall a tiempo", format="%.3f"),
                    "precision_a_tiempo": st.column_config.NumberColumn(
                        "Precision a tiempo", format="%.3f"),
                },
            )
            st.caption(
                "Subir el umbral detecta más envíos a tiempo pero deja pasar "
                "más retrasos; bajarlo hace lo contrario."
            )

    with st.expander("Ver reporte de clasificación por clase"):
        st.dataframe(cargar_csv("reporte_clasificacion.csv", index_col=0)
                     .round(4), width="stretch")

# ------------------------------------------------------------
# K-MEANS
# ------------------------------------------------------------

with pestanas[3]:
    encabezado_seccion(
        "Segmentación de envíos con K-Means",
        "Los envíos se agrupan en 3 segmentos a partir de sus variables "
        "numéricas estandarizadas.",
    )
    perfil = cargar_csv("perfil_clusters.csv", index_col=0)
    descripciones = describir_grupos()
    indicadores([
        (f"Grupo {g}", f"{perfil.loc[g, 'porcentaje_retrasos']:.1f} %",
         f"con retraso · {miles(perfil.loc[g, 'envios'])} envíos")
        for g in perfil.index
    ])

    figura("segmentacion_kmeans.png",
           "Izquierda: variables que más separan los grupos. Centro: "
           "proyección PCA. Derecha: porcentaje de retrasos por grupo.")

    subtitulo("Perfil promedio de cada grupo")
    tabla_perfil = perfil.drop(columns=["retraso"]).copy()
    tabla_perfil.insert(0, "Descripción", [descripciones[g]
                                          for g in tabla_perfil.index])
    tabla_perfil = tabla_perfil.rename(columns={
        **{v: etiqueta_variable(v) for v in config.VARIABLES_KMEANS},
        "envios": "Envíos", "porcentaje_retrasos": "Con retraso (%)",
    })
    tabla_perfil.index = [f"Grupo {g}" for g in tabla_perfil.index]
    st.dataframe(tabla_perfil.round(2), width="stretch")

    g1, g2 = st.columns([3, 2], gap="large")
    with g1:
        figura("kmeans_codo_silueta.png",
               "Método del codo y coeficiente de silueta para k de 2 a 8.")
    with g2:
        with st.container(border=True, key="tarjeta_5"):
            subtitulo("Evaluación del número de grupos")
            st.dataframe(
                cargar_csv("kmeans_evaluacion_k.csv"), hide_index=True,
                width="stretch",
                column_config={
                    "k": "k",
                    "inercia": st.column_config.NumberColumn(
                        "Inercia", format="%.0f"),
                    "silueta": st.column_config.NumberColumn(
                        "Silueta", format="%.4f"),
                },
            )
            st.caption(
                "Una silueta cercana a 0.1 indica que los datos, generados "
                "de forma uniforme, no forman grupos naturales muy marcados."
            )

# ------------------------------------------------------------
# RED NEURONAL (CNN)
# ------------------------------------------------------------

with pestanas[4]:
    encabezado_seccion(
        "Reconocimiento de dígitos con una red convolucional",
        "La red se entrenó con 60,000 imágenes de MNIST y se evaluó con "
        "10,000 imágenes que no vio durante el entrenamiento.",
    )
    if not hay_cnn:
        nota("La red neuronal no se ejecutó (EJECUTAR_CNN = 0).")
    else:
        cr = resumen["cnn"]
        indicadores([
            ("Accuracy", pct(cr["accuracy"], 2)),
            ("Imágenes mal clasificadas",
             f"{cr['errores_total']} de {miles(cr['total'])}"),
            ("Seguridad media al acertar", pct(cr["seguridad_aciertos"])),
            ("Seguridad media al fallar", pct(cr["seguridad_errores"])),
        ])

        if "indice_cnn" not in st.session_state:
            st.session_state.indice_cnn = 0

        with st.container(border=True, key="tarjeta_6"):
            subtitulo("Probar una imagen")
            s1, s2 = st.columns([3, 1], vertical_alignment="bottom")
            with s2:
                if st.button("Elegir al azar", width="stretch"):
                    st.session_state.indice_cnn = int(
                        np.random.randint(0, 10_000))
            with s1:
                indice = st.number_input(
                    "Número de imagen de prueba (0 a 9,999)", min_value=0,
                    max_value=9999, step=1, key="indice_cnn",
                )

            modulo_cnn, modelo_cnn, prueba, dispositivo = cargar_cnn()
            res = modulo_cnn.predecir_imagen(modelo_cnn, prueba, int(indice),
                                             dispositivo)
            acierto = res["real"] == res["predicho"]

            p1, p2 = st.columns([1, 2], gap="large")
            with p1:
                st.image(np.clip(res["imagen"], 0, 1), width=200,
                         caption=f"Imagen {res['indice']}", clamp=True)
            with p2:
                st.markdown(
                    insignia("La red acertó" if acierto
                             else "La red se equivocó",
                             "exito" if acierto else "alerta"),
                    unsafe_allow_html=True,
                )
                indicadores([
                    ("Número real", res["real"]),
                    ("Número reconocido", res["predicho"]),
                    ("Seguridad de la red", pct(res["seguridad"])),
                ])
                subtitulo("Probabilidad asignada a cada dígito")
                grafica_barras(
                    pd.DataFrame({"Dígito": [str(i) for i in range(10)],
                                  "Probabilidad": res["probabilidades"]}),
                    "Dígito", "Probabilidad", "Dígito", "Probabilidad",
                    formato_y=".0%", dominio_y=[0, 1], alto=190,
                    resaltar=str(res["predicho"]),
                )

        st.divider()
        encabezado_seccion(
            "Análisis de errores",
            "Las confusiones más frecuentes ocurren entre dígitos de trazo "
            "parecido.",
        )
        g1, g2 = st.columns([3, 2], gap="large")
        with g1:
            figura("matriz_confusion_cnn.png",
                   "Matriz de confusión de la red (escala logarítmica de "
                   "color).")
        with g2:
            with st.container(border=True, key="tarjeta_7"):
                subtitulo("Confusiones más frecuentes")
                st.dataframe(
                    cargar_csv("cnn_confusiones.csv").head(8),
                    hide_index=True, width="stretch",
                    column_config={"real": "Real", "predicho": "Predicho",
                                   "veces": "Veces"},
                )
                subtitulo("Errores por dígito")
                st.dataframe(
                    cargar_csv("cnn_errores_por_digito.csv"),
                    hide_index=True, width="stretch",
                    column_config={
                        "digito": "Dígito", "imagenes": "Imágenes",
                        "errores": "Errores",
                        "porcentaje_error": st.column_config.NumberColumn(
                            "Error (%)", format="%.2f"),
                    },
                )
        figura("errores_cnn.png",
               "Ejemplos de imágenes que la red clasificó de forma incorrecta.")

# ------------------------------------------------------------
# VERIFICACION
# ------------------------------------------------------------

with pestanas[5]:
    ver = resumen["verificacion"]
    encabezado_seccion(
        "Verificación general",
        "Las cuatro validaciones del programa original se ejecutan con "
        "assert al final de main.py; si alguna fallara, el programa se "
        "detendría con un error.",
    )
    filas = "".join(
        f"<li><span>{esc(texto)}</span>{insignia('Correcto', 'exito')}</li>"
        for texto in ver["validaciones"]
    )
    st.markdown(f'<ul class="verificacion">{filas}</ul>',
                unsafe_allow_html=True)

    subtitulo("Columnas del conjunto final")
    st.write(", ".join(ver["columnas"]))
    st.caption(f"Tiempo total de la última ejecución de main.py: "
               f"{resumen['tiempos_s']['total']} s.")
