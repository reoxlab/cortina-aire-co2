#!/usr/bin/env python3
"""Renderiza el vídeo Reox Lab «cortina-aire-co2» (1080x1920, 30 fps, 52 s).

Usa los campos OpenFOAM extraídos en campos.npz (corridas off/on ya
simuladas en HAL: café/cuarto a 20 °C y 1 093 ppm, calle a 0 °C y
426 ppm, puerta abierta 60 s). Dibuja dos paneles con la misma escala
de CO2, partículas advectadas con el campo U simulado, medidores en
vivo de CO2 y temperatura en la fila, gráficos en vivo, veredicto con
cifras medidas, leyenda de palabra clave y la tarjeta oficial exacta.

Uso: render.py INICIO FIN SALIDA.mp4   (rango de fotogramas, para
renderizar en paralelo por tramos en Magi; nunca en /tmp).
"""
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS, DUR = 1080, 1920, 30, 52.0
N_FRAMES = int(FPS * DUR)
TARJETA_DESDE = 49.2  # últimos 2.8 s: tarjeta oficial exacta
BASE = os.path.dirname(os.path.abspath(__file__))
_npz = np.load(os.path.join(BASE, "campos.npz"))
# Todo a RAM una sola vez: acceder al .npz descomprime en cada lectura.
DATOS = {clave: _npz[clave] for clave in _npz.files}
X_MIN, X_MAX, Y_MIN, Y_MAX, DX = [float(v) for v in DATOS["ejes"]]
PANEL_X, PANEL_W = 30, 1020
PANEL_H = int(PANEL_W * (Y_MAX - Y_MIN) / (X_MAX - X_MIN))  # 372 px
PANEL_A_Y, PANEL_B_Y = 400, 845

# Paleta vino/dorado/carbón de la marca.
CARBON = (18, 16, 24)
VINO = (74, 18, 38)
DORADO = (232, 184, 96)
CREMA = (246, 238, 222)
GRIS = (170, 164, 178)
CIAN = (110, 210, 255)
TEAL = (64, 200, 178)
ROJO = (232, 96, 80)

# Cifras medidas a 60 s (comparacion.csv de la corrida en HAL).
MEDIDO = {
    "off_co2": 621.3, "on_co2": 847.7,
    "off_t": 2.0, "on_t": 11.9,
    "eficacia": 48.9, "precursor": 1092.9,
    "off_kg": 7.37, "on_kg": 3.76,
}

FUENTE = os.path.expanduser("~/.fonts/Montserrat-Variable.ttf")
_cache_fuentes = {}


def fuente(tam, peso="Bold"):
    """Devuelve la fuente Montserrat del tamaño y peso pedidos, con caché.

    Parámetros: tam en px y peso variable (Regular, SemiBold, Bold,
    ExtraBold). Devuelve un ImageFont listo para dibujar.
    """
    clave = (tam, peso)
    if clave not in _cache_fuentes:
        f = ImageFont.truetype(FUENTE, tam)
        try:
            f.set_variation_by_name(peso)
        except Exception:
            pass
        _cache_fuentes[clave] = f
    return _cache_fuentes[clave]


def tiempo_sim(t_video):
    """Mapea el tiempo del vídeo al tiempo simulado (s), continuo.

    Parámetro: t_video en segundos. Devuelve t simulado 0..60: el
    fenómeno arranca en movimiento y se congela en 60 s para el
    veredicto y la leyenda.
    """
    if t_video < 6:
        return t_video * 10.0 / 6.0
    if t_video < 12:
        return 10.0 + (t_video - 6) * 10.0 / 6.0
    if t_video < 34:
        return 20.0 + (t_video - 12) * 40.0 / 22.0
    return 60.0


def interpola_historia(nombre, t_sim):
    """Interpola CO2 (ppm) y T (°C) de la fila desde la historia medida.

    Parámetros: nombre de corrida (off/on) y t simulado. Devuelve la
    pareja (co2, temperatura) interpolada linealmente entre muestras.
    """
    hist = DATOS[nombre + "_historia"]
    co2 = float(np.interp(t_sim, hist[:, 0], hist[:, 1]))
    temp = float(np.interp(t_sim, hist[:, 0], hist[:, 2]))
    return co2, temp


# Escala de color del CO2, idéntica en ambos paneles (400..1 200 ppm).
PARADAS = np.array([
    [400, 86, 178, 255], [650, 42, 192, 172], [850, 242, 192, 72],
    [1050, 232, 112, 52], [1200, 164, 34, 66],
], dtype=np.float64)


def campo_a_imagen(nombre, t_sim):
    """Convierte el campo CO2 de una corrida en imagen RGB del panel.

    Parámetros: nombre de corrida y t simulado; interpola entre los dos
    planos guardados (cada 0.5 s). Devuelve imagen PANEL_W x PANEL_H.
    """
    campos = DATOS[nombre + "_CO2"].astype(np.float32)
    pos = min(max(t_sim / 0.5, 0.0), len(campos) - 1.001)
    i0, frac = int(pos), pos - int(pos)
    rejilla = campos[i0] * (1 - frac) + campos[i0 + 1] * frac
    valores = np.clip(rejilla, PARADAS[0, 0], PARADAS[-1, 0])
    rgb = np.empty(valores.shape + (3,), dtype=np.uint8)
    for canal in range(3):
        rgb[:, :, canal] = np.interp(
            valores, PARADAS[:, 0], PARADAS[:, canal + 1]).astype(np.uint8)
    img = Image.fromarray(np.flipud(rgb), "RGB")
    return img.resize((PANEL_W, PANEL_H), Image.BILINEAR)


def velocidad_en(nombre, t_sim, xs, ys):
    """Muestrea la velocidad simulada (Ux, Uy) en posiciones dadas.

    Parámetros: corrida, t simulado y arrays de posiciones en metros.
    Devuelve (ux, uy) en m/s por vecino más cercano en la rejilla.
    """
    indice = int(min(max(round(t_sim / 0.5), 0), 120))
    ix = np.clip(((xs - X_MIN) / DX).astype(int), 0, DATOS[nombre + "_Ux"].shape[2] - 1)
    iy = np.clip(((ys - Y_MIN) / DX).astype(int), 0, DATOS[nombre + "_Ux"].shape[1] - 1)
    ux = DATOS[nombre + "_Ux"][indice, iy, ix].astype(np.float64)
    uy = DATOS[nombre + "_Uy"][indice, iy, ix].astype(np.float64)
    return ux, uy


def trayectorias(nombre, semilla, n_part=330):
    """Advecta partículas con el campo U simulado para todo el vídeo.

    Parámetros: corrida, semilla reproducible y número de partículas.
    Devuelve array (N_FRAMES, n_part, 2) de posiciones en metros. La
    velocidad visual se escala a 0.30 para que el chorro de 6 m/s se
    lea sin perder el mecanismo; la dirección y el contraste son los
    del campo simulado. Las partículas renacen en la calle, la puerta
    o el interior según azar con semilla fija.
    """
    rng = np.random.default_rng(semilla)
    pos = np.column_stack([rng.uniform(-1.6, 6.5, n_part),
                           rng.uniform(0.05, 2.65, n_part)])
    edad = rng.uniform(0, 6, n_part)
    vida = rng.uniform(3.5, 8.0, n_part)
    salida = np.empty((N_FRAMES, n_part, 2), dtype=np.float32)
    for fotograma in range(N_FRAMES):
        t_video = fotograma / FPS
        t_sim = tiempo_sim(t_video)
        salida[fotograma] = pos
        ux, uy = velocidad_en(nombre, t_sim, pos[:, 0], pos[:, 1])
        # En el veredicto el campo es el de 60 s: el aire sigue moviéndose.
        paso = 0.30 / FPS * (1.8 if t_video >= 34 else 1.0)
        pos = pos + np.column_stack([ux, uy]) * paso
        edad += 1.0 / FPS
        muertas = ((edad > vida) | (pos[:, 0] < -1.7) | (pos[:, 0] > 6.6)
                   | (pos[:, 1] < 0.02) | (pos[:, 1] > 3.05))
        if muertas.any():
            n = int(muertas.sum())
            zona = rng.random(n)
            nuevas = np.empty((n, 2))
            calle = zona < 0.45
            puerta = (zona >= 0.45) & (zona < 0.65)
            dentro = zona >= 0.65
            nuevas[calle] = np.column_stack(
                [rng.uniform(-1.65, -0.1, calle.sum()),
                 rng.uniform(0.05, 2.4, calle.sum())])
            nuevas[puerta] = np.column_stack(
                [rng.uniform(-0.05, 0.35, puerta.sum()),
                 rng.uniform(0.05, 2.1, puerta.sum())])
            nuevas[dentro] = np.column_stack(
                [rng.uniform(0.4, 6.5, dentro.sum()),
                 rng.uniform(0.05, 2.65, dentro.sum())])
            pos[muertas] = nuevas
            edad[muertas] = 0.0
            vida[muertas] = rng.uniform(3.5, 8.0, n)
    return salida


TRAYECTORIAS = {}


def px(x):
    """Convierte una coordenada x en metros a píxel dentro del panel.

    Parámetro: x en metros del dominio. Devuelve el desplazamiento en
    px desde el borde izquierdo del panel.
    """
    return (x - X_MIN) / (X_MAX - X_MIN) * PANEL_W


def py(y):
    """Convierte una coordenada y en metros a píxel dentro del panel.

    Parámetro: y en metros sobre el suelo. Devuelve el desplazamiento
    en px desde el borde superior del panel.
    """
    return PANEL_H - (y - Y_MIN) / (Y_MAX - Y_MIN) * PANEL_H


def texto_centrado(dibujo, cx, y, texto, fnt, color=CREMA):
    """Dibuja texto centrado horizontalmente en cx a la altura y.

    Parámetros: lienzo de dibujo, centro x, y superior, texto, fuente
    y color. No devuelve nada.
    """
    caja = dibujo.textbbox((0, 0), texto, font=fnt)
    dibujo.text((cx - (caja[2] - caja[0]) / 2 - caja[0], y), texto,
                font=fnt, fill=color)


def envuelve(texto, fnt, ancho_max, dibujo):
    """Parte un texto en líneas que caben en ancho_max píxeles.

    Parámetros: texto, fuente, ancho máximo y lienzo para medir.
    Devuelve la lista de líneas.
    """
    lineas, actual = [], ""
    for palabra in texto.split():
        prueba = (actual + " " + palabra).strip()
        if dibujo.textlength(prueba, font=fnt) <= ancho_max or not actual:
            actual = prueba
        else:
            lineas.append(actual)
            actual = palabra
    if actual:
        lineas.append(actual)
    return lineas


def dibuja_persona(dibujo, ox, oy, cx_m, mira_derecha, color_ropa, patron, fase):
    """Dibuja una persona de pie (silueta con abrigo) en el panel.

    Parámetros: lienzo, origen del panel, centro x en metros, sentido
    de la mirada, color de ropa, patrón (0 liso, 1 rayas, 2 puntos) y
    fase para el balanceo/respiración. No devuelve nada; el patrón
    distingue personas sin depender solo del color.
    """
    cx = ox + px(cx_m)
    balanceo = math.sin(fase) * 2.0
    suelo = oy + py(0)
    # Piernas y botas.
    for dx in (-13, 13):
        dibujo.line([cx + dx * 0.6, oy + py(0.85), cx + dx, suelo - 6],
                    fill=(30, 28, 40), width=15)
        dibujo.rounded_rectangle([cx + dx - 13, suelo - 12, cx + dx + 15, suelo],
                                 radius=5, fill=(22, 20, 30))
    # Abrigo con patrón.
    torso = [cx - 30 + balanceo, oy + py(1.48), cx + 30 + balanceo, oy + py(0.78)]
    dibujo.rounded_rectangle(torso, radius=16, fill=color_ropa,
                             outline=(20, 18, 28), width=3)
    if patron == 1:
        for yy in range(int(torso[1]) + 16, int(torso[3]) - 8, 20):
            dibujo.line([torso[0] + 5, yy, torso[2] - 5, yy],
                        fill=(246, 238, 222), width=5)
    elif patron == 2:
        for yy in range(int(torso[1]) + 18, int(torso[3]) - 10, 24):
            for xx in range(int(torso[0]) + 14, int(torso[2]) - 8, 24):
                dibujo.ellipse([xx - 4, yy - 4, xx + 4, yy + 4],
                               fill=(246, 238, 222))
    # Brazo hacia el mostrador o hacia la cola.
    sentido = 1 if mira_derecha else -1
    dibujo.line([cx + sentido * 24 + balanceo, oy + py(1.38),
                 cx + sentido * 44, oy + py(1.02)],
                fill=color_ropa, width=14)
    # Cabeza, gorro de invierno y bufanda.
    cabeza_y = oy + py(1.62)
    dibujo.ellipse([cx - 21 + balanceo, cabeza_y - 24, cx + 21 + balanceo,
                    cabeza_y + 22], fill=(236, 196, 160),
                   outline=(20, 18, 28), width=3)
    dibujo.pieslice([cx - 23 + balanceo, cabeza_y - 30, cx + 23 + balanceo,
                     cabeza_y + 14], start=180, end=360, fill=(120, 34, 58))
    dibujo.rounded_rectangle([cx - 24 + balanceo, cabeza_y + 16,
                              cx + 24 + balanceo, cabeza_y + 34],
                             radius=8, fill=DORADO)
    # Vaho de la respiración: círculos que crecen y se desvanecen.
    for k in range(3):
        avance = ((fase / (2 * math.pi)) + k / 3.0) % 1.0
        r = 4 + avance * 13
        vx = cx + sentido * (26 + avance * 42)
        vy = cabeza_y + 6 - avance * 16
        alfa = int(120 * (1 - avance))
        dibujo.ellipse([vx - r, vy - r * 0.7, vx + r, vy + r * 0.7],
                       outline=(240, 246, 255, alfa), width=3)


def dibuja_escena(img, ox, oy, encendida, t_video):
    """Dibuja la escena reconocible sobre el campo de CO2 del panel.

    Parámetros: imagen, origen del panel, si la cortina está encendida
    y tiempo del vídeo (nieve, lámparas, vaho). No devuelve nada.
    Incluye calle nevada con farola y casas, fachada con puerta abierta,
    unidad de cortina, mostrador, lámparas, planta, perchero y las
    cinco personas de la simulación en sus posiciones reales.
    """
    capa = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    suelo = oy + py(0)
    # Casas de la calle al fondo y farola.
    for hx, hh, tono in ((-1.68, 2.5, (26, 30, 52)), (-1.05, 2.9, (32, 36, 62))):
        d.rectangle([ox + px(hx), oy + py(hh), ox + px(hx + 0.55), suelo],
                    fill=tono + (190,))
        for wy in (0.7, 1.35, 2.0):
            if wy < hh - 0.3:
                d.rectangle([ox + px(hx + 0.12), oy + py(wy + 0.35),
                             ox + px(hx + 0.34), oy + py(wy)],
                            fill=(250, 205, 120, 200))
    farola_x = ox + px(-0.55)
    d.line([farola_x, suelo, farola_x, oy + py(2.55)], fill=(30, 32, 44, 255), width=7)
    d.line([farola_x, oy + py(2.55), farola_x + 34, oy + py(2.62)],
           fill=(30, 32, 44, 255), width=6)
    brillo = 200 + int(40 * math.sin(t_video * 2.1))
    d.ellipse([farola_x + 22, oy + py(2.72), farola_x + 52, oy + py(2.42)],
              fill=(255, 220, 150, brillo))
    # Nieve cayendo en la calle (determinista por tiempo).
    rng = np.random.default_rng(7)
    copos = rng.random((46, 3))
    for fx, fy, vel in copos:
        nx = ox + px(-1.75 + fx * 1.75)
        ny = oy + ((fy + t_video * vel * 0.055) % 1.0) * PANEL_H
        r = 2.0 + vel * 2.4
        d.ellipse([nx - r, ny - r, nx + r, ny + r], fill=(255, 255, 255, 215))
    # Suelo: acera nevada fuera, baldosas dentro.
    d.rectangle([ox, suelo - 7, ox + px(0.12), suelo], fill=(226, 236, 248, 255))
    d.rectangle([ox + px(0.12), suelo - 7, ox + PANEL_W, suelo],
                fill=(96, 64, 48, 255))
    for tx in np.arange(0.12, 6.62, 0.55):
        d.line([ox + px(tx), suelo - 7, ox + px(tx), suelo],
               fill=(60, 40, 30, 255), width=2)
    # Fachada sobre la puerta, techo y pared del fondo.
    d.rectangle([ox + px(0.0), oy + py(3.10), ox + px(0.12), oy + py(2.10)],
                fill=(88, 52, 58, 255), outline=(20, 18, 28, 255), width=3)
    d.rectangle([ox + px(0.12), oy + py(2.82), ox + px(6.62), oy + py(2.70)],
                fill=(70, 44, 52, 255))
    # Ático sobre el techo y tejas: tapa el campo fuera del cuarto.
    d.rectangle([ox + px(0.12), oy, ox + px(6.62), oy + py(2.82)],
                fill=(36, 28, 44, 255))
    for tx in np.arange(0.2, 6.6, 0.42):
        d.arc([ox + px(tx), oy + py(3.06), ox + px(tx + 0.42), oy + py(2.80)],
              start=0, end=180, fill=(150, 70, 62, 255), width=5)
    d.rectangle([ox + px(6.50), oy + py(2.70), ox + px(6.62), suelo],
                fill=(88, 52, 58, 255), outline=(20, 18, 28, 255), width=3)
    # Letrero del café sobre la puerta.
    d.rounded_rectangle([ox + px(-0.62), oy + py(3.02), ox + px(0.30), oy + py(2.66)],
                        radius=8, fill=(40, 16, 30, 235), outline=DORADO + (255,), width=3)
    texto_centrado(d, ox + px(-0.16), oy + py(2.99), "CAFÉ",
                   fuente(30, "ExtraBold"), DORADO)
    # Marco de la puerta y hoja abierta hacia la calle.
    for borde in (0.0, 0.12):
        d.line([ox + px(borde), oy + py(2.10), ox + px(borde), suelo],
               fill=(46, 30, 26, 255), width=8)
    d.line([ox + px(0.0), oy + py(2.10), ox + px(0.12), oy + py(2.10)],
           fill=(46, 30, 26, 255), width=8)
    d.polygon([(ox + px(0.0), oy + py(2.06)), (ox + px(-0.52), oy + py(1.86)),
               (ox + px(-0.52), oy + py(0.06)), (ox + px(0.0), suelo)],
              fill=(120, 72, 44, 150), outline=(46, 30, 26, 255))
    d.rectangle([ox + px(-0.46), oy + py(1.70), ox + px(-0.10), oy + py(1.05)],
                outline=(246, 238, 222, 190), width=3)
    # Unidad de cortina de aire sobre la puerta (posición simulada).
    ux0, ux1 = ox + px(0.12), ox + px(0.42)
    uy0, uy1 = oy + py(2.40), oy + py(2.15)
    cuerpo = (52, 56, 72, 255) if encendida else (74, 72, 82, 255)
    d.rounded_rectangle([ux0, uy0, ux1, uy1], radius=7, fill=cuerpo,
                        outline=DORADO + (255,) if encendida else (150, 148, 160, 255),
                        width=3)
    for i in range(4):
        yy = uy0 + 6 + i * 7
        d.line([ux0 + 5, yy, ux1 - 5, yy], fill=(190, 198, 214, 255), width=3)
    if encendida:
        # Chorro animado: flechas descendentes inclinadas hacia la calle.
        for k in range(4):
            avance = (t_video * 1.6 + k / 4.0) % 1.0
            jx = ox + px(0.16 - avance * 0.34)
            jy = oy + py(2.12 - avance * 2.02)
            d.line([jx + 12, jy - 34, jx, jy], fill=(150, 226, 255, 235), width=7)
            d.polygon([(jx - 9, jy - 4), (jx + 11, jy - 12), (jx, jy + 14)],
                      fill=(150, 226, 255, 235))
        d.ellipse([ux1 - 14, uy0 + 4, ux1 - 4, uy0 + 14], fill=(120, 255, 170, 255))
    else:
        d.line([ux0 + 4, uy0 + 4, ux1 - 4, uy1 - 4], fill=ROJO + (220,), width=5)
        d.line([ux0 + 4, uy1 - 4, ux1 - 4, uy0 + 4], fill=ROJO + (220,), width=5)
    # Lámparas colgantes, menú, planta y perchero.
    for lx in (1.7, 3.0, 4.3):
        d.line([ox + px(lx), oy + py(2.70), ox + px(lx), oy + py(2.42)],
               fill=(30, 28, 40, 255), width=4)
        d.polygon([(ox + px(lx) - 24, oy + py(2.28)), (ox + px(lx) + 24, oy + py(2.28)),
                   (ox + px(lx) + 10, oy + py(2.44)), (ox + px(lx) - 10, oy + py(2.44))],
                  fill=(150, 44, 66, 255), outline=(20, 18, 28, 255))
        d.ellipse([ox + px(lx) - 8, oy + py(2.30), ox + px(lx) + 8, oy + py(2.20)],
                  fill=(255, 224, 160, 255))
    d.rounded_rectangle([ox + px(0.52), oy + py(2.52), ox + px(1.24), oy + py(1.92)],
                        radius=6, fill=(34, 40, 38, 235), outline=DORADO + (255,), width=3)
    texto_centrado(d, ox + px(0.88), oy + py(2.50), "MENÚ", fuente(24, "Bold"), DORADO)
    for i, ancho in enumerate((0.5, 0.38, 0.46)):
        yy = oy + py(2.22 - i * 0.13)
        d.line([ox + px(0.64), yy, ox + px(0.64 + ancho), yy],
               fill=(226, 232, 220, 220), width=4)
    # Mostrador con tazas y vitrina.
    d.rectangle([ox + px(4.85), oy + py(1.10), ox + px(5.45), suelo],
                fill=(122, 78, 50, 255), outline=(20, 18, 28, 255), width=3)
    d.rectangle([ox + px(4.80), oy + py(1.16), ox + px(5.50), oy + py(1.10)],
                fill=(70, 44, 30, 255))
    for tx in (4.95, 5.12, 5.30):
        d.rounded_rectangle([ox + px(tx), oy + py(1.26), ox + px(tx) + 20, oy + py(1.16)],
                            radius=4, fill=(246, 238, 222, 255))
    d.rectangle([ox + px(4.90), oy + py(0.92), ox + px(5.40), oy + py(0.45)],
                outline=(220, 240, 255, 200), width=3)
    for i in range(3):
        d.ellipse([ox + px(4.98 + i * 0.14), oy + py(0.66),
                   ox + px(5.08 + i * 0.14), oy + py(0.50)],
                  fill=(232, 184, 96, 255))
    # Planta junto a la puerta y perchero con abrigos.
    d.polygon([(ox + px(0.62), suelo), (ox + px(0.86), suelo),
               (ox + px(0.82), oy + py(0.34)), (ox + px(0.66), oy + py(0.34))],
              fill=(150, 70, 52, 255))
    for ang in (-0.7, -0.3, 0.1, 0.5):
        d.line([ox + px(0.74), oy + py(0.34),
                ox + px(0.74) + math.sin(ang) * 52, oy + py(0.34) - math.cos(ang) * 74],
               fill=(52, 140, 84, 255), width=7)
    d.line([ox + px(6.30), suelo, ox + px(6.30), oy + py(1.80)],
           fill=(46, 30, 26, 255), width=7)
    d.polygon([(ox + px(6.16), oy + py(1.78)), (ox + px(6.44), oy + py(1.78)),
               (ox + px(6.40), oy + py(1.10)), (ox + px(6.20), oy + py(1.10))],
              fill=(70, 96, 150, 255))
    # Las cinco personas en sus posiciones simuladas.
    personas = [(1.60, True, (150, 44, 66), 1), (2.60, True, (46, 110, 140), 2),
                (3.60, True, (196, 132, 44), 0), (4.60, True, (84, 130, 84), 1),
                (6.00, False, (96, 64, 140), 2)]
    for i, (cx_m, mira, ropa, patron) in enumerate(personas):
        dibuja_persona(d, ox, oy, cx_m, mira, ropa, patron,
                       t_video * 1.4 + i * 1.7)
    img.paste(Image.alpha_composite(img.convert("RGBA"), capa).convert("RGB"), (0, 0))


def dibuja_particulas(img, nombre, ox, oy, fotograma):
    """Dibuja partículas advectadas con estela sobre un panel.

    Parámetros: imagen, corrida, origen del panel e índice de
    fotograma. No devuelve nada. Cian en la calle, crema dentro: el
    color sigue a la posición, no a la identidad de la partícula.
    """
    capa = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(capa)
    tray = TRAYECTORIAS[nombre]
    ahora = tray[fotograma]
    antes = tray[max(fotograma - 3, 0)]
    for (x0, y0), (x1, y1) in zip(antes, ahora):
        if abs(x1 - x0) > 0.6 or abs(y1 - y0) > 0.6:
            continue  # renacimiento: sin estela que cruce la escena
        color = (150, 226, 255, 185) if x1 < 0.12 else (255, 244, 214, 135)
        d.line([ox + px(x0), oy + py(y0), ox + px(x1), oy + py(y1)],
               fill=color, width=2)
        d.ellipse([ox + px(x1) - 2.4, oy + py(y1) - 2.4,
                   ox + px(x1) + 2.4, oy + py(y1) + 2.4], fill=color)
    img.paste(Image.alpha_composite(img.convert("RGBA"), capa).convert("RGB"), (0, 0))


def dibuja_panel(img, nombre, oy, t_sim, t_video, fotograma):
    """Compone un panel completo: campo, escena, partículas y medidores.

    Parámetros: imagen, corrida, y superior del panel, tiempos e índice
    de fotograma. No devuelve nada. Los medidores muestran CO2 y T de
    la fila medidos en la simulación, en vivo.
    """
    campo = campo_a_imagen(nombre, t_sim)
    img.paste(campo, (PANEL_X, oy))
    dibuja_escena(img, PANEL_X, oy, nombre == "on", t_video)
    dibuja_particulas(img, nombre, PANEL_X, oy, fotograma)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([PANEL_X, oy, PANEL_X + PANEL_W, oy + PANEL_H],
                        radius=14, outline=DORADO, width=3)
    co2, temp = interpola_historia(nombre, t_sim)
    # Medidores en vivo arriba a la derecha del panel.
    mx = PANEL_X + PANEL_W - 372
    d.rounded_rectangle([mx, oy + 12, mx + 360, oy + 86], radius=12,
                        fill=(16, 14, 24), outline=DORADO, width=2)
    d.text((mx + 16, oy + 20), "CO₂ fila", font=fuente(26, "SemiBold"), fill=GRIS)
    texto_co2 = f"{co2:,.0f} ppm".replace(",", " ")
    d.text((mx + 16, oy + 48), texto_co2, font=fuente(34, "ExtraBold"), fill=CREMA)
    d.text((mx + 196, oy + 20), "T fila", font=fuente(26, "SemiBold"), fill=GRIS)
    d.text((mx + 196, oy + 48), f"{temp:.1f} °C", font=fuente(34, "ExtraBold"),
           fill=CIAN if temp < 8 else DORADO)
    # Etiquetas de calle e interior.
    d.rounded_rectangle([PANEL_X + 12, oy + PANEL_H - 48, PANEL_X + 292, oy + PANEL_H - 12],
                        radius=9, fill=(16, 14, 24))
    d.text((PANEL_X + 24, oy + PANEL_H - 42), "CALLE 0 °C · 426 ppm",
           font=fuente(23, "Bold"), fill=CIAN)


def dibuja_graficos(img, t_sim):
    """Dibuja los gráficos en vivo de CO2 y temperatura de la fila.

    Parámetros: imagen y t simulado actual. No devuelve nada. Cada
    gráfico lleva ambas corridas con la misma escala y un cursor en el
    instante actual; la leyenda usa trazo continuo/punteado además del
    color para no depender solo del color.
    """
    d = ImageDraw.Draw(img)
    cajas = [(30, 1296, 525, 1564, "CO₂ en la fila (ppm)", 550, 1200, 1),
             (555, 1296, 1050, 1564, "Temperatura en la fila (°C)", 0, 22, 2)]
    for x0, y0, x1, y1, titulo, vmin, vmax, columna in cajas:
        d.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=(26, 22, 36),
                            outline=(90, 80, 104), width=2)
        d.text((x0 + 18, y0 + 12), titulo, font=fuente(27, "Bold"), fill=CREMA)
        gx0, gy0, gx1, gy1 = x0 + 58, y0 + 58, x1 - 18, y1 - 42
        for frac in (0.0, 0.5, 1.0):
            yy = gy1 - frac * (gy1 - gy0)
            d.line([gx0, yy, gx1, yy], fill=(58, 52, 72), width=1)
            valor = vmin + frac * (vmax - vmin)
            d.text((x0 + 8, yy - 13), f"{valor:.0f}", font=fuente(21, "SemiBold"),
                   fill=GRIS)
        for t_marca in (0, 20, 40, 60):
            xx = gx0 + t_marca / 60 * (gx1 - gx0)
            d.text((xx - 12, gy1 + 8), f"{t_marca}s", font=fuente(21, "SemiBold"),
                   fill=GRIS)
        for nombre, color, punteado in (("off", CIAN, False), ("on", DORADO, True)):
            hist = DATOS[nombre + "_historia"]
            puntos = []
            for fila in hist:
                if fila[0] > t_sim:
                    break
                xx = gx0 + fila[0] / 60 * (gx1 - gx0)
                yy = gy1 - (np.clip(fila[columna], vmin, vmax) - vmin) / (vmax - vmin) * (gy1 - gy0)
                puntos.append((xx, yy))
            if len(puntos) > 1:
                if punteado:
                    for a, b in zip(puntos[::2], puntos[1::2]):
                        d.line([a, b], fill=color, width=4)
                else:
                    d.line(puntos, fill=color, width=4)
            if puntos:
                ex, ey = puntos[-1]
                d.ellipse([ex - 7, ey - 7, ex + 7, ey + 7], fill=color,
                          outline=(16, 14, 24), width=2)
    # Leyenda común bajo los títulos de panel ya etiquetados; aquí basta
    # recordar el trazo: continuo = apagada, punteado dorado = encendida.


def dibuja_barras_veredicto(img, avance):
    """Dibuja las barras del veredicto a 60 s con cifras medidas.

    Parámetros: imagen y avance 0..1 de la animación de barras. No
    devuelve nada. Tres contrastes con la misma escala por magnitud:
    CO2, temperatura y aire de la calle que entró (eficacia).
    """
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([30, 1290, 1050, 1582], radius=14, fill=(26, 22, 36),
                        outline=DORADO, width=2)
    filas = [
        ("CO₂ en la fila", MEDIDO["off_co2"], MEDIDO["on_co2"], 1200, "ppm", "{:.0f}"),
        ("Temperatura en la fila", MEDIDO["off_t"], MEDIDO["on_t"], 22, "°C", "{:.1f}"),
        ("Aire de la calle dentro", MEDIDO["off_kg"], MEDIDO["on_kg"], 8.5, "kg*", "{:.2f}"),
    ]
    y = 1302
    for etiqueta, v_off, v_on, vmax, unidad, formato in filas:
        d.text((58, y), etiqueta, font=fuente(28, "Bold"), fill=CREMA)
        for i, (valor, color, nombre) in enumerate(
                ((v_off, CIAN, "apagada"), (v_on, DORADO, "encendida"))):
            by = y + 34 + i * 28
            d.text((58, by), nombre, font=fuente(23, "SemiBold"), fill=color)
            bx0, bx1 = 230, 850
            d.rounded_rectangle([bx0, by + 2, bx1, by + 24], radius=7,
                                fill=(44, 40, 58))
            ancho = (bx1 - bx0) * min(valor / vmax, 1.0) * avance
            if ancho > 14:
                d.rounded_rectangle([bx0, by + 2, bx0 + ancho, by + 24],
                                    radius=7, fill=color)
            d.text((bx1 + 14, by), formato.format(valor) + " " + unidad,
                   font=fuente(26, "ExtraBold"), fill=CREMA)
        y += 88
    d.text((58, y - 4), "*media tira de 1 m; eficacia de la cortina: 48.9 % menos aire de la calle",
           font=fuente(22, "SemiBold"), fill=GRIS)


def dibuja_codigo(img):
    """Dibuja el fragmento de código breve a mitad del vídeo.

    Parámetro: imagen. No devuelve nada. Cuatro líneas que resumen el
    modelo y la eficacia medida, sin tapar los paneles.
    """
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([30, 1296, 1050, 1564], radius=14, fill=(14, 16, 26),
                        outline=TEAL, width=2)
    d.text((58, 1316), "El modelo, en 4 líneas", font=fuente(28, "Bold"), fill=TEAL)
    lineas = [
        "# OpenFOAM · k-ω SST · CO₂ como escalar pasivo",
        "chorro = 6.0 m/s  # ranura 0.06 m, 20° a la calle",
        "CO2_fila = media_en_volumen(caja_de_la_cola)",
        "E = 1 - M_encendida / M_apagada   # eficacia",
    ]
    mono = ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", 28)
    for i, linea in enumerate(lineas):
        d.text((58, 1366 + i * 48), linea, font=mono,
               fill=(190, 226, 255) if i else (150, 200, 170))


def fondo():
    """Crea el fondo carbón/vino con viñeta suave del fotograma.

    Sin parámetros. Devuelve imagen RGB 1080x1920.
    """
    grad = np.zeros((H, W, 3), dtype=np.float64)
    for canal, (arriba, abajo) in enumerate(zip((34, 20, 36), (14, 12, 20))):
        grad[:, :, canal] = np.linspace(arriba, abajo, H)[:, None]
    img = Image.fromarray(grad.astype(np.uint8), "RGB")
    # Resplandor vino tras el título.
    capa = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    dc = ImageDraw.Draw(capa)
    dc.ellipse([-260, -320, 760, 560], fill=VINO + (110,))
    dc.ellipse([520, 1380, 1340, 2160], fill=(44, 24, 54, 90))
    capa = capa.filter(ImageFilter.GaussianBlur(120))
    return Image.alpha_composite(img.convert("RGBA"), capa).convert("RGB")


FONDO = fondo()
LOGO = Image.open(os.path.join(BASE, "logo-v2.png")).convert("RGB")
# Recorte del R dorado (el activo es cuadrado con fondo oscuro).
_lw, _lh = LOGO.size
LOGO = LOGO.crop((int(_lw * 0.165), int(_lh * 0.135),
                  int(_lw * 0.845), int(_lh * 0.865))).resize((104, 112), Image.LANCZOS)
TARJETA = Image.open(os.path.join(BASE, "tarjeta-suscripcion-oficial.png")).convert("RGB")


def dibuja_cabecera(img):
    """Dibuja logo v2 dorado, marca, serie y crédito OpenFOAM.

    Parámetro: imagen. No devuelve nada. El logo va visible en todo el
    vídeo salvo sobre la tarjeta oficial exacta.
    """
    img.paste(LOGO, (34, 18))
    d = ImageDraw.Draw(img)
    d.text((156, 30), "REOX LAB", font=fuente(44, "ExtraBold"), fill=CREMA)
    d.text((158, 84), "AIRE EN CASA EN INVIERNO", font=fuente(25, "Bold"),
           fill=DORADO)
    texto = "Modelado con OpenFOAM"
    ancho = d.textlength(texto, font=fuente(25, "Bold")) + 36
    d.rounded_rectangle([W - 30 - ancho, 42, W - 30, 96], radius=27,
                        fill=(26, 22, 36), outline=TEAL, width=2)
    d.text((W - 30 - ancho + 18, 56), texto, font=fuente(25, "Bold"), fill=TEAL)


def textos_acto(t_video):
    """Devuelve título, subtítulo y pie según el acto del vídeo.

    Parámetro: tiempo del vídeo. Devuelve (titulo, subtitulo, pie) en
    español, con decimales con punto y cifras medidas.
    """
    if t_video < 6:
        return ("¿La cortina de aire deja\nel CO₂ atrapado dentro?",
                "Puerta abierta · calle a 0 °C · dentro 20 °C y 1 093 ppm",
                "Dos cuartos idénticos, cinco personas, un minuto de puerta "
                "abierta. Solo cambia la cortina sobre la puerta.")
    if t_video < 12:
        return ("El mecanismo",
                "Chorro de 6.0 m/s hacia abajo, inclinado hacia la calle",
                "Con la puerta cerrada, la ventilación mantiene 1 092.9 ppm: "
                "es un equilibrio, no un cuarto sellado. Al abrir, el aire "
                "frío entra por abajo y el caliente sale por arriba.")
    if t_video < 34:
        if t_video < 18:
            pie = ("Sin cortina, la fila respira aire de la calle: el CO₂ "
                   "cae rápido… y el cuarto se enfría igual de rápido.")
        elif t_video < 24:
            pie = ("A los 30 s: apagada 725 ppm y 5.5 °C; encendida "
                   "950 ppm y 15.0 °C. Mismo reloj, misma escala.")
        elif t_video < 30:
            pie = ("El chorro frena el intercambio por la puerta: guarda "
                   "el calor… y también guarda el CO₂.")
        else:
            pie = ("El color es CO₂: azul, aire de la calle; ámbar y rojo, "
                   "aire respirado. Las partículas siguen el flujo simulado.")
        return ("60 segundos con la\npuerta abierta",
                "CO₂ y temperatura de la fila, medidos en vivo", pie)
    if t_video < 43:
        return ("Veredicto a los 60 s",
                "Apagada: 621 ppm y 2.0 °C · Encendida: 848 ppm y 11.9 °C",
                "La cortina conserva el calor, pero retiene el CO₂. "
                "No sustituye ventilar: hace otra cosa.")
    return ("La respuesta corta",
            "Sí: frena el frío y también frena la renovación del aire",
            "Un minuto, puerta quieta y sin calefacción: esto mide el "
            "contraste entre paneles, no tu casa exacta.")


def dibuja_fotograma(fotograma):
    """Compone un fotograma completo del vídeo.

    Parámetro: índice de fotograma 0..N_FRAMES-1. Devuelve imagen RGB
    1080x1920. Desde TARJETA_DESDE devuelve la tarjeta oficial exacta,
    sin ningún elemento encima.
    """
    t_video = fotograma / FPS
    if t_video >= TARJETA_DESDE:
        return TARJETA.copy()
    t_sim = tiempo_sim(t_video)
    img = FONDO.copy()
    dibuja_cabecera(img)
    d = ImageDraw.Draw(img)
    titulo, subtitulo, pie = textos_acto(t_video)
    # Entrada suave del título en cada cambio de acto.
    y_titulo = 152
    for linea in titulo.split("\n"):
        texto_centrado(d, W / 2, y_titulo, linea, fuente(52, "ExtraBold"))
        y_titulo += 62
    texto_centrado(d, W / 2, 282, subtitulo, fuente(29, "SemiBold"), GRIS)
    # Reloj simulado grande a la derecha del título en el acto central.
    if 12 <= t_video < 34:
        d.rounded_rectangle([W - 236, 196, W - 30, 268], radius=14,
                            fill=(26, 22, 36), outline=DORADO, width=2)
        texto_centrado(d, W - 133, 208, f"t = {t_sim:.0f} s",
                       fuente(40, "ExtraBold"), DORADO)
    # Etiquetas de panel con trazo de referencia para los gráficos.
    d.text((PANEL_X + 4, 348), "—  CORTINA APAGADA", font=fuente(32, "ExtraBold"),
           fill=CIAN)
    d.text((PANEL_X + 4, 793), "- -  CORTINA ENCENDIDA", font=fuente(32, "ExtraBold"),
           fill=DORADO)
    dibuja_panel(img, "off", PANEL_A_Y, t_sim, t_video, fotograma)
    dibuja_panel(img, "on", PANEL_B_Y, t_sim, t_video, fotograma)
    d = ImageDraw.Draw(img)
    # Escala de color del CO2, común a ambos paneles.
    sx0, sx1, sy = 300, 780, 1242
    for i in range(sx1 - sx0):
        valor = 400 + 800 * i / (sx1 - sx0)
        color = tuple(int(np.interp(valor, PARADAS[:, 0], PARADAS[:, c + 1]))
                      for c in range(3))
        d.line([sx0 + i, sy, sx0 + i, sy + 20], fill=color, width=1)
    d.text((sx0 - 196, sy - 4), "CO₂  400", font=fuente(25, "Bold"), fill=GRIS)
    d.text((sx1 + 14, sy - 4), "1 200 ppm", font=fuente(25, "Bold"), fill=GRIS)
    # Zona inferior según acto: gráficos, código, barras o palabra clave.
    if t_video < 18 or 24 <= t_video < 34:
        dibuja_graficos(img, t_sim)
    elif 18 <= t_video < 24:
        dibuja_codigo(img)
    elif 34 <= t_video < 43:
        avance = min(max((t_video - 34.3) / 2.2, 0.0), 1.0)
        dibuja_barras_veredicto(img, 1 - (1 - avance) ** 3)
    else:
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([30, 1296, 1050, 1564], radius=18,
                            fill=(40, 16, 30), outline=DORADO, width=3)
        lineas = envuelve(
            "Comenta CORTINA y te compartimos la simulación y su código "
            "público en GitHub", fuente(46, "ExtraBold"), 920, d)
        y = 1346
        for linea in lineas:
            texto_centrado(d, W / 2, y, linea, fuente(46, "ExtraBold"))
            y += 58
        texto_centrado(d, W / 2, y + 12, "Palabra clave: CORTINA",
                       fuente(30, "Bold"), DORADO)
    # Pie explicativo envuelto y barra de progreso.
    d = ImageDraw.Draw(img)
    y = 1596
    for linea in envuelve(pie, fuente(34, "SemiBold"), 980, d)[:4]:
        texto_centrado(d, W / 2, y, linea, fuente(34, "SemiBold"), CREMA)
        y += 46
    d.rounded_rectangle([30, 1852, 1050, 1866], radius=7, fill=(44, 40, 58))
    d.rounded_rectangle([30, 1852, 30 + 1020 * t_video / DUR, 1866],
                        radius=7, fill=DORADO)
    texto_centrado(d, W / 2, 1884, "@reoxlab · Ciencia y tecnología sin humo",
                   fuente(26, "SemiBold"), GRIS)
    return img


def renderiza_tramo(inicio, fin, salida):
    """Renderiza un tramo de fotogramas a un mp4 sin audio vía ffmpeg.

    Parámetros: fotograma inicial, final exclusivo y ruta de salida.
    No devuelve nada; escribe el segmento con libx264 crf 17.
    """
    TRAYECTORIAS["off"] = trayectorias("off", 11)
    TRAYECTORIAS["on"] = trayectorias("on", 23)
    proceso = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
         "-pix_fmt", "yuv420p", salida],
        stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for fotograma in range(inicio, fin):
        img = dibuja_fotograma(fotograma)
        proceso.stdin.write(img.tobytes())
        if fotograma % 120 == 0:
            print("fotograma", fotograma, flush=True)
    proceso.stdin.close()
    proceso.wait()
    if proceso.returncode != 0:
        raise RuntimeError(f"ffmpeg falló con código {proceso.returncode}")


def main():
    """Punto de entrada: renderiza el tramo pedido por argumentos.

    Sin parámetros propios; lee sys.argv. Devuelve 0 si todo va bien.
    """
    if sys.argv[1] == "muestras":
        # Guarda fotogramas de control para leerlos antes del render total.
        TRAYECTORIAS["off"] = trayectorias("off", 11)
        TRAYECTORIAS["on"] = trayectorias("on", 23)
        for fotograma in (90, 270, 600, 900, 1140, 1350, 1530):
            ruta = os.path.join(BASE, f"muestra-{fotograma}.png")
            dibuja_fotograma(fotograma).save(ruta)
            print("muestra", ruta)
        return 0
    inicio, fin, salida = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    renderiza_tramo(inicio, fin, salida)
    print("tramo listo", inicio, fin, salida)
    return 0


if __name__ == "__main__":
    sys.exit(main())
