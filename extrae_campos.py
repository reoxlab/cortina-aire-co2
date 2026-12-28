#!/usr/bin/env python3
"""Extrae campos del plano medio OpenFOAM a rejillas compactas para el render.

Lee los section.vtk (ASCII) de las corridas off/on ya simuladas en HAL,
promedia los puntos en celdas de 0.025 m y guarda CO2, T, Ux, Uy cada
0.5 s simulados (0 a 60 s) en un .npz float16. También reduce las
historias del monitor a tiempo, CO2 en la fila y temperatura en la fila.
"""
import csv
import os
import sys

import numpy as np

BASE = os.path.expanduser("~/cortina-aire/co2")
SALIDA = os.path.expanduser("~/cortina-co2-build")
X_MIN, X_MAX, Y_MIN, Y_MAX, DX = -1.75, 6.75, 0.0, 3.10, 0.025
NX = int(round((X_MAX - X_MIN) / DX))
NY = int(round((Y_MAX - Y_MIN) / DX))


def lee_vtk(ruta):
    """Lee un section.vtk ASCII y devuelve puntos y campos por punto.

    Parámetros: ruta al archivo VTK. Devuelve (puntos Nx2, dict de campos).
    Lo no obvio: el bloque POLYGONS se salta contando enteros; los campos
    vienen en FIELD attributes con nombre, componentes y conteo.
    """
    with open(ruta, "rb") as f:
        datos = f.read().split()
    # Cabecera: # vtk DataFile Version 2.0 / sampleSurface / ASCII /
    # DATASET POLYDATA / POINTS n float, luego 3n números.
    i = datos.index(b"POINTS")
    n = int(datos[i + 1])
    puntos = np.array(datos[i + 3:i + 3 + 3 * n], dtype=np.float64).reshape(n, 3)
    j = datos.index(b"POLYGONS")
    n_pol, total_pol = int(datos[j + 1]), int(datos[j + 2])
    k = j + 3 + total_pol
    assert datos[k] == b"POINT_DATA", datos[k]
    assert datos[k + 2] == b"FIELD", datos[k + 2]
    n_campos = int(datos[k + 4])
    k += 5
    campos = {}
    for _ in range(n_campos):
        nombre = datos[k].decode()
        comp, conteo = int(datos[k + 1]), int(datos[k + 2])
        assert conteo == n
        valores = np.array(datos[k + 4:k + 4 + comp * n], dtype=np.float64)
        campos[nombre] = valores.reshape(n, comp)
        k += 4 + comp * n
    return puntos[:, :2], campos


def a_rejilla(puntos, valores):
    """Promedia valores por punto en la rejilla regular de salida.

    Parámetros: puntos Nx2 en metros y valores N. Devuelve array NYxNX
    float32; las celdas sin puntos (sólidos) quedan en NaN para que el
    render las pinte como pared/mobiliario.
    """
    ix = np.clip(((puntos[:, 0] - X_MIN) / DX).astype(int), 0, NX - 1)
    iy = np.clip(((puntos[:, 1] - Y_MIN) / DX).astype(int), 0, NY - 1)
    dentro = ((puntos[:, 0] >= X_MIN) & (puntos[:, 0] < X_MAX)
              & (puntos[:, 1] >= Y_MIN) & (puntos[:, 1] < Y_MAX))
    suma = np.zeros(NY * NX)
    cuenta = np.zeros(NY * NX)
    idx = iy[dentro] * NX + ix[dentro]
    np.add.at(suma, idx, valores[dentro])
    np.add.at(cuenta, idx, 1.0)
    rejilla = np.full(NY * NX, np.nan)
    ok = cuenta > 0
    rejilla[ok] = suma[ok] / cuenta[ok]
    return rejilla.reshape(NY, NX).astype(np.float32)


def rellena(rejilla):
    """Rellena NaN por el vecino válido más cercano en horizontal.

    Parámetro: rejilla NYxNX con NaN en sólidos. Devuelve copia sin NaN;
    el render dibuja los sólidos encima, así que el relleno solo evita
    bordes duros de color junto a paredes y personas.
    """
    salida = rejilla.copy()
    for fila in range(NY):
        validos = np.where(~np.isnan(salida[fila]))[0]
        if len(validos) == 0:
            salida[fila] = 0.0
            continue
        huecos = np.where(np.isnan(salida[fila]))[0]
        cerca = validos[np.argmin(np.abs(huecos[:, None] - validos[None, :]), axis=1)]
        salida[fila, huecos] = salida[fila, cerca]
    return salida


def extrae_corrida(nombre):
    """Extrae una corrida (off u on) completa a arrays apilados por tiempo.

    Parámetro: nombre de la corrida. Devuelve dict con CO2, T, Ux, Uy
    de forma (121, NY, NX) float16, cada 0.5 s de 0 a 60 s.
    """
    tiempos = [round(0.5 * i, 3) for i in range(121)]
    apilado = {c: [] for c in ("CO2", "T", "Ux", "Uy")}
    for t in tiempos:
        etiqueta = ("%g" % t)
        ruta = os.path.join(BASE, "runs", nombre, "postProcessing",
                            "planes", etiqueta, "section.vtk")
        puntos, campos = lee_vtk(ruta)
        apilado["CO2"].append(rellena(a_rejilla(puntos, campos["CO2"][:, 0])))
        apilado["T"].append(rellena(a_rejilla(puntos, campos["T"][:, 0]) - 273.15))
        apilado["Ux"].append(rellena(a_rejilla(puntos, campos["U"][:, 0])))
        apilado["Uy"].append(rellena(a_rejilla(puntos, campos["U"][:, 1])))
        if int(t) == t and int(t) % 10 == 0:
            print(nombre, "t=", t, flush=True)
    return {c: np.array(v, dtype=np.float16) for c, v in apilado.items()}


def reduce_historia(nombre):
    """Reduce la historia del monitor a tiempo, CO2 y T de la fila.

    Parámetro: nombre de la corrida. Devuelve array Nx3 float32 con
    t (s), CO2 en la fila (ppm) y temperatura en la fila (°C), muestreado
    a lo sumo cada 0.1 s para el gráfico y los medidores en vivo.
    """
    ruta = os.path.join(BASE, "resultados", nombre + "_historia.csv")
    filas, ultimo = [], -1.0
    with open(ruta, newline="") as f:
        for fila in csv.DictReader(f):
            t = float(fila["time_s"])
            if t - ultimo >= 0.099 or t == 60.0:
                filas.append((t, float(fila["queueCO2_ppm"]),
                              float(fila["queueT_K"]) - 273.15))
                ultimo = t
    return np.array(filas, dtype=np.float32)


def main():
    """Ejecuta la extracción completa y guarda campos.npz en SALIDA.

    Sin parámetros; devuelve 0. Imprime rangos medidos como control.
    """
    os.makedirs(SALIDA, exist_ok=True)
    datos = {}
    for nombre in ("off", "on"):
        campos = extrae_corrida(nombre)
        for clave, valor in campos.items():
            datos[nombre + "_" + clave] = valor
            print(nombre, clave, valor.shape,
                  float(np.nanmin(valor)), float(np.nanmax(valor)), flush=True)
        datos[nombre + "_historia"] = reduce_historia(nombre)
    datos["ejes"] = np.array([X_MIN, X_MAX, Y_MIN, Y_MAX, DX], dtype=np.float64)
    np.savez_compressed(os.path.join(SALIDA, "campos.npz"), **datos)
    print("guardado", os.path.join(SALIDA, "campos.npz"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
