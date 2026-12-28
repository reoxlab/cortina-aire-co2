# Cortina de aire y CO₂: ¿conserva el calor o atrapa el aire?

Serie «Aire en casa en invierno» — Reox Lab. Ciencia y tecnología sin humo.

Dos cuartos idénticos en invierno, simulados con OpenFOAM: calle a 0 °C y
426 ppm de CO₂, dentro 20 °C y 1 093 ppm, cinco personas y la puerta abierta
durante 60 segundos. La única diferencia es la cortina de aire sobre la
puerta, con un chorro de 6.0 m/s.

## Cifras medidas (fila, a los 60 s de puerta abierta)

| Caso | CO₂ | Temperatura |
|---|---|---|
| Cortina apagada | 621 ppm | 2.0 °C |
| Cortina encendida | 848 ppm | 11.9 °C |

Con la cortina encendida entró 48.9 % menos aire de la calle. Conserva el
calor, pero también retiene el CO₂: no sustituye ventilar, hace otra cosa.

Con la puerta cerrada, la ventilación mantiene 1 092.9 ppm: es un equilibrio,
no un cuarto sellado.

## Límites honestos

Un minuto, puerta quieta, sin calefacción ni gente entrando. El modelo mide
el contraste entre encendida y apagada, no una casa exacta. El CO₂ es señal
de ventilación, no un límite de salud.

## Archivos

- `extrae_campos.py` — extrae los campos de la simulación OpenFOAM.
- `render.py` — renderiza el vídeo 1080×1920, 30 fps.

Modelado con OpenFOAM.
