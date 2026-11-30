"""Control de tu diario frente a lo que el estudio considera normal.

Compara tu R acumulado con las bandas del percentil 5 y 95 de 3.000 trayectorias simuladas
con las operaciones de 2019-2026 (cartera de 5 al día). Si vas por debajo del percentil 5,
tu ejecución o el mercado se están comportando peor de lo que el estudio permite: para,
revisa precios de entrada, deslizamientos y si alguna operación incumplía las reglas.

Uso: python control.py diario.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

AQUI = Path(__file__).resolve().parent


def main(ruta: str) -> None:
    d = pd.read_csv(ruta)
    b = json.loads((AQUI / "bandas.json").read_text())
    n = len(d)
    acum = d.R.sum()
    k = min(n, len(b["p5"])) - 1
    print(f"Operaciones: {n} · R acumulado: {acum:+.1f} · R medio: {d.R.mean():+.3f} · acierto {(d.R > 0).mean():.0%}")
    print(f"Esperado tras {n}: mediana {b['p50'][k]:+.1f}R, banda del 90 % [{b['p5'][k]:+.1f}, {b['p95'][k]:+.1f}]")
    racha = mx = 0
    for x in d.R:
        racha = racha + 1 if x < 0 else 0
        mx = max(mx, racha)
    print(f"Peor racha de pérdidas: {mx} (normal: hasta 12-15)")
    stops = (d.R <= -0.95).mean()
    print(f"Operaciones que tocaron el stop: {stops:.0%} (estudio: ~50 %)")
    if n >= 30 and acum < b["p5"][k]:
        print("ALERTA: por debajo del percentil 5. Para y revisa antes de seguir.")
    elif n < 30:
        print("Aún pocas operaciones para juzgar nada: sigue las reglas.")
    else:
        print("Dentro de lo normal.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(AQUI / "diario.csv"))
