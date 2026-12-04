# ============================================================
# cnn.py - ACTIVIDAD 4: Aprendizaje profundo
#
# Red neuronal convolucional que reconoce digitos de MNIST.
# Entrena (o carga) la red, la evalua, analiza sus errores y
# predice cualquier imagen de prueba con su nivel de seguridad.
# ============================================================

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config

MEDIA_MNIST = 0.1307
DESVIACION_MNIST = 0.3081

EPOCAS = 5
LOTE_ENTRENAMIENTO = 128
LOTE_PRUEBA = 256
TASA_APRENDIZAJE = 0.001


class RedCNN(nn.Module):
    """Misma arquitectura que el programa original."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))   # 32 x 14 x 14
        x = self.pool(self.relu(self.conv2(x)))   # 64 x 7 x 7
        x = x.view(x.size(0), -1)                 # 3136
        x = self.relu(self.fc1(x))                # 128
        return self.fc2(x)                        # 10


def obtener_dispositivo():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cargar_mnist():
    """Descarga (una sola vez) y regresa los conjuntos de MNIST."""
    transformacion = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MEDIA_MNIST,), (DESVIACION_MNIST,)),
    ])
    entrenamiento = datasets.MNIST(
        config.DIR_MNIST, train=True, download=True, transform=transformacion
    )
    prueba = datasets.MNIST(
        config.DIR_MNIST, train=False, download=True, transform=transformacion
    )
    return entrenamiento, prueba


def entrenar(modelo, entrenamiento, dispositivo, epocas=EPOCAS):
    """Ciclo de entrenamiento original. Regresa la perdida por epoca."""
    cargador = DataLoader(
        entrenamiento, batch_size=LOTE_ENTRENAMIENTO, shuffle=True
    )
    perdida = nn.CrossEntropyLoss()
    optimizador = optim.Adam(modelo.parameters(), lr=TASA_APRENDIZAJE)

    historial = []
    for epoca in range(epocas):
        modelo.train()
        perdida_total = 0.0
        for imagenes, etiquetas in cargador:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)
            optimizador.zero_grad()
            error = perdida(modelo(imagenes), etiquetas)
            error.backward()
            optimizador.step()
            perdida_total += error.item()
        promedio = perdida_total / len(cargador)
        historial.append(promedio)
        print(f"Epoca {epoca + 1}: Perdida {promedio:.4f}")
    return historial


def obtener_modelo(entrenamiento, dispositivo, ruta=None, reentrenar=None):
    """
    Carga los pesos guardados si existen; si no, entrena y guarda.
    Regresa (modelo, fue_entrenado, historial_perdida).
    """
    ruta = config.RUTA_CNN if ruta is None else ruta
    reentrenar = config.REENTRENAR if reentrenar is None else reentrenar

    ruta_historial = ruta + ".historial.json"
    modelo = RedCNN().to(dispositivo)

    if os.path.exists(ruta) and not reentrenar:
        modelo.load_state_dict(
            torch.load(ruta, map_location=dispositivo, weights_only=True)
        )
        modelo.eval()
        historial = []
        if os.path.exists(ruta_historial):
            with open(ruta_historial, encoding="utf-8") as archivo:
                historial = json.load(archivo)
        return modelo, False, historial

    historial = entrenar(modelo, entrenamiento, dispositivo)
    torch.save(modelo.state_dict(), ruta)
    # La perdida por epoca solo existe al entrenar: se guarda junto
    # al modelo para poder consultarla cuando el modelo se carga.
    with open(ruta_historial, "w", encoding="utf-8") as archivo:
        json.dump(historial, archivo)
    modelo.eval()
    return modelo, True, historial


def evaluar(modelo, prueba, dispositivo):
    """Predicciones y seguridad (softmax) para todo el conjunto de prueba."""
    cargador = DataLoader(prueba, batch_size=LOTE_PRUEBA, shuffle=False)
    reales, predichos, seguridades = [], [], []

    modelo.eval()
    with torch.no_grad():
        for imagenes, etiquetas in cargador:
            probabilidades = torch.softmax(
                modelo(imagenes.to(dispositivo)), dim=1
            )
            seguridad, prediccion = probabilidades.max(dim=1)
            reales.append(etiquetas.numpy())
            predichos.append(prediccion.cpu().numpy())
            seguridades.append(seguridad.cpu().numpy())

    reales = np.concatenate(reales)
    predichos = np.concatenate(predichos)
    seguridades = np.concatenate(seguridades)
    aciertos = reales == predichos

    matriz = np.zeros((10, 10), dtype=int)
    np.add.at(matriz, (reales, predichos), 1)

    por_digito = pd.DataFrame({
        "digito": range(10),
        "imagenes": matriz.sum(axis=1),
        "errores": matriz.sum(axis=1) - np.diag(matriz),
    })
    por_digito["porcentaje_error"] = (
        por_digito["errores"] / por_digito["imagenes"] * 100
    )

    errores = pd.DataFrame({
        "indice": np.flatnonzero(~aciertos),
        "real": reales[~aciertos],
        "predicho": predichos[~aciertos],
        "seguridad": seguridades[~aciertos],
    })
    confusiones = (
        errores.groupby(["real", "predicho"]).size()
        .reset_index(name="veces")
        .sort_values("veces", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "accuracy": float(aciertos.mean()),
        "total": int(len(reales)),
        "errores_total": int((~aciertos).sum()),
        "matriz": matriz,
        "por_digito": por_digito,
        "errores": errores,
        "confusiones": confusiones,
        "seguridad_aciertos": float(seguridades[aciertos].mean()),
        "seguridad_errores": float(seguridades[~aciertos].mean())
        if (~aciertos).any() else float("nan"),
    }


def predecir_imagen(modelo, prueba, indice, dispositivo=None):
    """
    Predice la imagen 'indice' del conjunto de prueba (0 a 9999).
    Regresa un diccionario con el numero real, el predicho, la
    seguridad de la red y las 10 probabilidades.
    """
    if not 0 <= indice < len(prueba):
        raise IndexError(f"El indice debe estar entre 0 y {len(prueba) - 1}")
    dispositivo = obtener_dispositivo() if dispositivo is None else dispositivo

    imagen, etiqueta_real = prueba[indice]
    modelo.eval()
    with torch.no_grad():
        salida = modelo(imagen.unsqueeze(0).to(dispositivo))
        probabilidades = torch.softmax(salida, dim=1)[0].cpu().numpy()

    prediccion = int(probabilidades.argmax())
    return {
        "indice": indice,
        "real": int(etiqueta_real),
        "predicho": prediccion,
        "seguridad": float(probabilidades[prediccion]),
        "probabilidades": probabilidades,
        "imagen": imagen.squeeze().numpy() * DESVIACION_MNIST + MEDIA_MNIST,
    }


def graficar_prediccion(resultado, ruta):
    plt.figure(figsize=(5, 5))
    plt.imshow(resultado["imagen"], cmap="gray")
    plt.title(
        f"Imagen {resultado['indice']} | Real: {resultado['real']} | "
        f"Predicho: {resultado['predicho']} "
        f"({resultado['seguridad'] * 100:.1f} %)"
    )
    plt.axis("off")
    plt.savefig(ruta, dpi=120)
    plt.close()


def graficar_matriz(matriz, ruta):
    plt.figure(figsize=(8, 7))
    # Escala logaritmica para que se distingan los pocos errores.
    plt.imshow(np.log1p(matriz), cmap="Blues")
    plt.title("Matriz de confusion - CNN (10,000 imagenes de prueba)")
    plt.xlabel("Numero predicho")
    plt.ylabel("Numero real")
    plt.xticks(range(10))
    plt.yticks(range(10))
    limite = np.log1p(matriz).max() / 2
    for i in range(10):
        for j in range(10):
            if matriz[i, j]:
                plt.text(
                    j, i, matriz[i, j], ha="center", va="center", fontsize=8,
                    color="white" if np.log1p(matriz[i, j]) > limite else "black",
                )
    plt.tight_layout()
    plt.savefig(ruta, dpi=120)
    plt.close()


def graficar_errores(prueba, errores, ruta, cantidad=12):
    muestra = errores.head(cantidad)
    columnas = 6
    filas = int(np.ceil(len(muestra) / columnas)) or 1
    fig, ejes = plt.subplots(filas, columnas, figsize=(12, 2.3 * filas))
    for eje in np.atleast_1d(ejes).ravel():
        eje.axis("off")
    for eje, (_, fila) in zip(np.atleast_1d(ejes).ravel(), muestra.iterrows()):
        imagen = prueba[int(fila["indice"])][0].squeeze().numpy()
        eje.imshow(imagen * DESVIACION_MNIST + MEDIA_MNIST, cmap="gray")
        eje.set_title(
            f"#{fila['indice']} real {fila['real']} dijo {fila['predicho']}",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def ejecutar_cnn():
    """Ejecuta la actividad 4 completa y regresa sus resultados."""
    torch.manual_seed(config.SEMILLA)
    dispositivo = obtener_dispositivo()

    entrenamiento, prueba = cargar_mnist()
    modelo, entrenado, historial = obtener_modelo(entrenamiento, dispositivo)
    evaluacion = evaluar(modelo, prueba, dispositivo)

    # Prediccion individual de la imagen 0, como el original.
    individual = predecir_imagen(modelo, prueba, 0, dispositivo)

    graficar_prediccion(
        individual, os.path.join(config.DIR_RESULTADOS, "prediccion_cnn.png")
    )
    graficar_matriz(
        evaluacion["matriz"],
        os.path.join(config.DIR_RESULTADOS, "matriz_confusion_cnn.png"),
    )
    graficar_errores(
        prueba, evaluacion["errores"],
        os.path.join(config.DIR_RESULTADOS, "errores_cnn.png"),
    )
    evaluacion["por_digito"].to_csv(
        os.path.join(config.DIR_RESULTADOS, "cnn_errores_por_digito.csv"),
        index=False,
    )
    evaluacion["confusiones"].to_csv(
        os.path.join(config.DIR_RESULTADOS, "cnn_confusiones.csv"),
        index=False,
    )

    return {
        "modelo": modelo,
        "prueba": prueba,
        "dispositivo": str(dispositivo),
        "entrenado": entrenado,
        "historial": historial,
        "evaluacion": evaluacion,
        "individual": individual,
    }
