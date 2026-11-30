# Kit de operación del hueco al alza

Herramientas para operar la estrategia validada en `research/plan_daytrading`:

- **Señal:** hueco al alza de más de 1 ATR sin resultados ni fusiones.
- **Entrada:** corto en la subasta de apertura.
- **Stop:** 0,5 ATR.
- **Salida:** a las 10:00 o al cierre de Nueva York.

El manual completo está en `../manual.html`.

**AVISO.** Son herramientas de investigación, no una recomendación de inversión. Pruébalas
primero en simulado.

| Archivo | Qué hace |
|---|---|
| `escaner.py` | Lista del día. Datos diarios y precio del premercado (Yahoo), descarte de resultados y fusiones con los 8-K de la SEC, puntuación y lista de 8 puntos, límite de la orden de apertura, stop y número de acciones. `--fecha AAAA-MM-DD` repasa un día pasado con su apertura real. |
| `modelo.json` | Pesos, medias y desviaciones de la puntuación (aprendidos con 2007-2018) y la lista de 8 puntos. |
| `sp500.csv` | Universo con sector GICS y CIK de la SEC. |
| `ordenes_ibkr.py` | Plantilla para Interactive Brokers (ib_insync): venta en corto limitada a la apertura (LOO), stop tras la ejecución y salida a la hora elegida. **Sin probar contra IBKR**: usar la cuenta de papel (puerto 7497). |
| `diario.csv` | Diario de operaciones (con la operación de ejemplo del 30-11-2026). |
| `control.py`, `bandas.json` | Compara tu R acumulado con las bandas del 5 % y 95 % esperadas (3.000 trayectorias de 2019-2026). |

## Uso diario (hora de España; una hora antes en las semanas de cambio de hora)

1. **15:10.** Ejecuta `python escaner.py --cuenta 25000 --riesgo 0.0025`. Antes, pon tu
   correo en `SEC_UA`: lo exige la SEC.
2. **15:20.** Revisa la lista y quita:
   - las acciones con noticias que no pasan por la SEC;
   - las que suben con fuerza en la última media hora.
3. **Antes de las 15:28.** Envía las órdenes LOO al precio `limite_apertura`, a mano o con
   `ordenes_ibkr.py`.
4. **15:31.** Pon los stops a `stop_dist` del precio de ejecución.
5. **Salida.** A las 16:00 o a las 21:55, según la regla que elijas, siempre la misma.
6. **Cada semana.** Apunta las operaciones en `diario.csv` y ejecuta `python control.py`.

Requisitos: Python 3.10+, pandas, numpy y requests. Para la plantilla de órdenes, también
ib_insync.
