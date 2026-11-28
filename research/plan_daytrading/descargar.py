"""Datos para el plan de daytrading (Yahoo):

- velas diarias de 20 años de todos los valores actuales del S&P 500, SPY, QQQ y el VIX
  (``data/cache/plan/diario/``);
- velas de 5 minutos de los últimos 60 días de todos ellos (``data/cache/plan/m5/``).

Uso: python research/plan_daytrading/descargar.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "bracket_intradia"))
import descargar as base  # noqa: E402

CACHE = ROOT / "data" / "cache" / "plan"


def universo() -> list[str]:
    sp = pd.read_csv(ROOT / "data" / "seed" / "sp500_constituents.csv")
    return sorted({s.replace(".", "-") for s in sp["Symbol"].astype(str)}) + ["SPY", "QQQ", "^VIX"]


def bajar(ticker: str, carpeta: str, intervalo: str, rango: str) -> None:
    destino = CACHE / carpeta / f"{ticker.replace('^', '_')}.json"
    if destino.exists():
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker.replace('^', '%5E')}"
           f"?interval={intervalo}&range={rango}")
    try:
        b = base._get(url, intentos=4)
    except RuntimeError:
        return
    if b:
        destino.write_bytes(b)


if __name__ == "__main__":
    u = universo()
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda t: bajar(t, "diario", "1d", "20y"), u))
        print("diario", len(list((CACHE / "diario").glob("*.json"))), "de", len(u), flush=True)
        list(ex.map(lambda t: bajar(t, "m5", "5m", "60d"), u))
        print("m5", len(list((CACHE / "m5").glob("*.json"))), "de", len(u), flush=True)
