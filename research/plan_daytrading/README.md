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

## Validación profesional (`informe_validacion.html`)

Regla fijada antes de validar: corto a la apertura en huecos al alza > 1 ATR sin resultados,
stop 0,5 ATR, salida al cierre. En cartera, como mucho 5 al día con 0,25 % de riesgo por
operación.

### Datos añadidos

- **SEC EDGAR, 8-K con hora de aceptación.** Clasifica cada hueco por la noticia publicada
  antes de abrir:
  - resultados (2.02);
  - fusiones y contratos (1.01, 1.02, 2.01);
  - directivos (5.02, 5.03);
  - otra noticia;
  - 8-K posterior;
  - sin 8-K.

  Completa los días de resultados de 2023-2026.
- **SEC XBRL y splits de Yahoo.** Capitalización point-in-time.
- **GICS.** Sector.
- **VIX y media de 200 días del SPY.** Régimen de mercado.

### Resultados

Por operación (todas las señales):

| Periodo | R por operación | IC 95 % (bootstrap por semanas) |
|---|---|---|
| 2007-2026 | +0,25 | [0,13; 0,39] |
| 2007-2018 | +0,36 | — |
| 2019-2026 | +0,15 | [−0,01; 0,31] |

Cartera (5 al día):

| Periodo | Sharpe | IC 95 % | Al año | Peor caída | Años positivos |
|---|---|---|---|---|---|
| 2007-2026 | 3,3 | [3,0; 3,7] | ≈+35 % | −10 % | 20 de 20 |
| 2019-2026 | 2,3 | [1,7; 2,9] | ≈+23 % | −9 % | 8 de 8 |

### Validación

- **Particiones aleatorias.** 1.000 por semanas y 1.000 por años: la regla es positiva en
  prueba en el 100 % de ellas (percentil 5: +0,15R).
- **Selección de parámetros en entrenamiento.** Entre 48 variantes, el 92 % de las veces gana
  "sin resultados ni fusiones, hueco > 2 ATR, stop 0,25 ATR". Su Sharpe por operación pasa de
  0,287 en entrenamiento a 0,283 en prueba: no hay sobreajuste.
- **Walk-forward 2010-2026.** La regla fija es positiva en 14 de 17 años, y la variante elegida
  cada año también.
- **Placebo.** Mismas fechas con acciones sin hueco: −0,04R. Mismas acciones en días sin
  hueco: −0,03R. Ni el percentil 99 de ninguno de los dos llega a cero.
- **Sharpe deflactado** (200 pruebas, varianza nula de muestreo): 1,00.

### Subgrupos

- **Noticias.** Resultados: 0,00R. Fusiones: +0,12R, con el cero dentro del intervalo. Sin
  8-K, otra noticia o 8-K posterior: entre +0,23 y +0,26R. Según el volumen del día (a
  posteriori): con menos de 1,5× la media, +0,44R; con 2,5-4×, −0,18R. Es el mecanismo de
  presión de la apertura frente a información.
- **Tamaño y liquidez.** Se devuelve más cuanto más pequeña y menos líquida es la empresa (Q1:
  +0,38R; Q5: +0,08R). En las megacaps el intervalo incluye el cero.
- **Sector.** Positivo en los 11. Más débil en energía, consumo discrecional y tecnología.
- **Tamaño del hueco.** Monótono: de +0,16R (1-1,25 ATR) a +0,79R (> 3 ATR).
- **Costes** (2019-2026):

  | Coste por lado + deslizamiento | Sharpe |
  |---|---|
  | 0,01 % + 0,01 % | 2,3 |
  | 0,03 % + 0,05 % | 1,8 |
  | 0,05 % + 0,10 % | 1,2 |
  | 0,10 % + 0,20 % | 0 |

- **Pata larga (comprar huecos a la baja).** +0,36R en 2007-2018 y −0,11R en 2019-2026. No se
  recomienda.

### Archivos

| Archivo | Qué hace |
|---|---|
| `sec.py` | descarga de la SEC (submissions, acciones en circulación) y de los splits de Yahoo |
| `eventos.py` | noticias, capitalización y sector de cada hueco (`data/cache/plan/huecos_atributos.parquet`) |
| `validacion.py` | particiones, walk-forward, bootstrap, placebo y DSR |
| `subgrupos.py` | tablas por subgrupo con intervalos |
| `estudio_profesional.py` | ejecuta todo y escribe `resultados/profesional/` |

## Inteligencia, psicología e implementación (`manual.html`, `kit/`)

Scripts: `inteligencia.py`, `puntuacion.py`, `micro.py`, `psicologia.py` y
`descargar_prepost.py`. Resultados en `resultados/{inteligencia,micro,psicologia}/`.

### Rasgos conocidos antes de abrir

R por operación del quintil bajo frente al alto (huecos sin resultados, 2007-2026):

- **Se devuelve más:**

  | Rasgo | Quintil bajo | Quintil alto |
  |---|---|---|
  | Hueco grande | +0,13 | +0,50 |
  | Rango de ayer | +0,12 | +0,55 |
  | Volumen de ayer | +0,12 | +0,51 |
  | Hueco propio (frente al SPY) | +0,20 | +0,50 |
  | Distancia al máximo de 52 semanas | +0,07 (lejos) | +0,38 (en máximos) |

- **Se devuelve más cuanto más bajo es el rasgo:**

  | Rasgo | Quintil bajo | Quintil alto |
  |---|---|---|
  | Volatilidad habitual (ATR %) | +0,39 | +0,10 |
  | Liquidez | +0,39 | +0,08 |
  | Recorrido de 5 días | +0,52 | +0,11 |
  | Huecos en el mismo sector | +0,46 (ninguno) | +0,19 |
  | Huecos en todo el S&P 500 | +0,38 | +0,15 |

- **Se devuelve menos en las 3 semanas tras resultados:** +0,07R.

### Puntuación

- **200 particiones aleatorias.** El mejor tercio da +0,44R en prueba, frente a +0,25R del
  total, y mejora en el 93 % de las particiones. Un modelo de árboles no la mejora.
- **Aprendida con 2007-2018 y medida en 2019-2026.** Tercio alto: +0,36R [0,21; 0,53]. Medio y
  bajo: +0,03 / +0,05R.
- **En cartera** no gana a los 5 huecos mayores (Sharpe 2,2 frente a 2,3). Solo con el tercio
  alto: Sharpe 2,2, peor caída −6 % y la mitad de operaciones.

### Microestructura (60 sesiones, septiembre-noviembre 2026; orientativo)

- **Señal antes de abrir.** El precio del premercado a las 9:25 anticipa la mayoría de las
  señales, pero no todas. Con un umbral de 1 ATR capta el 67 %, y el 28 % de las marcadas no
  llegan a 1 ATR en la apertura. La solución es una orden LOO con límite en cierre de ayer + 1 ATR.
- **Cómo se forma el hueco:**
  - abrir en el máximo del premercado: +0,26R;
  - subida fuerte en la última media hora antes de abrir: −0,06R;
  - formado tras el cierre de ayer: más vuelta que formado en el premercado, con muy pocos casos.
- **Entrada.** A las 9:35 conserva la ventaja; esperar al color de la primera vela no ayuda.
- **Stops.** Salta en el 43 % de las operaciones, con una mediana de 10 minutos, y el 69 %
  antes de las 10:00. Las que siguen vivas a las 10:00 ganan +0,72R de media.
- **Salida.** A las 10:00: +0,21R, frente a +0,20R al cierre. Con 3 años de velas de 1 hora,
  salir a las 10:30 da el 80 % de lo que da el cierre.

### Psicología (cartera de 5 al día, 2019-2026)

- El 50 % de las operaciones acaban en el stop y el 51 % de los días con operación son
  negativos.
- Hubo 262 sesiones seguidas sin nuevo máximo de ganancias.
- Probabilidad de ir en negativo: 21 % tras 50 operaciones, 12 % tras 100 y 3 % tras 250.
- Rachas de pérdidas: típicas de 8-10 seguidas, de hasta 15 en el peor caso.
- `kit/bandas.json` da las bandas de control para `kit/control.py`.
