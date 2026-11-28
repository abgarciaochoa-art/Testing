# Plan de daytrading: qué funciona entrando a la apertura (S&P 500, 2007-2026)

Estrategias de apertura a cierre con un solo stop, probadas con 20 años de velas diarias de los
valores actuales del S&P 500 (2,1 millones de días-acción con precio ≥ 5 $ y ≥ 20 M$ de volumen
diario). Con un solo stop, la vela diaria basta para simularlas sin ambigüedad: si el máximo (o
el mínimo) toca el stop, −1R; si no, el resultado al cierre. Verificación con velas de 5 minutos
(60 días). Informe: `informe.html`.

## Conclusiones

- **Comprar fuerza en la apertura pierde.** Con stop de 0,5 ATR:

  | Idea | R por operación | t |
  |---|---|---|
  | Abrir junto al máximo de 52 semanas | −0,08 | −7,4 (negativo los 20 años) |
  | Abrir sobre el máximo de 52 semanas | −0,13 | −7,7 |
  | "Gap and go" (seguir un hueco > 1 ATR) | −0,08 | −6,0 |

  NR7, cierre fuerte, ruptura de 20 días con volumen, momento de 1 mes, valores más volátiles
  y VIX alto dan entre 0 y negativo. Es el "coste oculto de comprar en la apertura" (Berkman
  et al. 2012): el momento se gana de noche y durante el día se da la vuelta (Lou, Polk y
  Skouras 2019).
- **Vender huecos al alza > 1 ATR sin resultados** (corto a la apertura, stop 0,5 ATR, salida
  al cierre) da +0,22R por operación (t 11,6), positivo en 16 de 20 años. Mejora con huecos
  mayores y funciona con cualquier stop.
  - Con resultados no funciona (+0,01).
  - En los índices (SPY, QQQ) tampoco.
  - Comprar huecos a la baja ganó hasta 2018 y pierde desde 2019; además, ese resultado está
    inflado por el sesgo de supervivencia.
- **Cartera** (máximo 5 operaciones al día, los huecos mayores, 0,25 % de riesgo por operación):

  | Periodo | R por operación | Al año | Sharpe | Peor caída | Años positivos |
  |---|---|---|---|---|---|
  | 2007-2026 | +0,29 | ≈+33 % | 2,8 | −24 % | 19 de 20 |
  | 2019-2026 | +0,15 | ≈+20 % | 1,6 | −24 % | 7 de 8 |

  - 2023: −55R (≈−14 %). 2026: +13R, plano.
  - Con costes de 3 + 5 pb, Sharpe de 2,3; con 5 + 10 pb, de 1,7.
- **Verificación con velas de 5 minutos** (septiembre-noviembre de 2026):
  - Entrando a la apertura: +0,08R. A las 9:35: +0,13R. A las 9:45: negativo.
  - La ventaja está en los primeros minutos y no es un precio de apertura erróneo.
  - La ruptura de apertura de 5 minutos en acciones en juego (Zarattini et al.) perdió en
    esos 45 días.

## Límites

- **Sesgo de supervivencia:** solo valores actuales. Favorece a los largos, así que va en contra
  de los cortos del plan.
- **Fechas de resultados:** muy incompletas desde 2023 (casi ninguna en 2026). En esos años se
  cuelan huecos de resultados, que no se devuelven.
- **No modelado:** noticias distintas de resultados, la diferencia entre el precio indicado antes
  de abrir y la apertura real, y la disponibilidad de títulos para ponerse corto.

## Archivos

| Archivo | Qué hace |
|---|---|
| `descargar.py` | Yahoo: 20 años de velas diarias y 60 días de 5 minutos de los 503 valores, SPY, QQQ y VIX |
| `diario.py` | panel diario con rasgos conocidos a la apertura y días de resultados (`data/external/consenso`) |
| `laboratorio.py` | las 26 estrategias, por stop y por tramos de años (`resultados/laboratorio.csv`) |
| `cartera.py` | el plan como cartera diaria (`resultados/cartera.csv`, `operaciones_hueco.csv`) |
| `m5.py` | paneles de 5 minutos para la verificación con entrada retrasada |
