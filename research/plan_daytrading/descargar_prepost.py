"""Velas de 5 minutos con pre y post mercado (4:00-20:00 de Nueva York) de los últimos 60 días
de todo el S&P 500 (Yahoo). Yahoo no da el volumen fuera de la sesión regular, solo precios.

Uso: python research/plan_daytrading/descargar_prepost.py
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import importlib.util  # noqa: E402

import descargar as D  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "bracket_descargar", AQUI.parent / "bracket_intradia" / "descargar.py")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


def bajar(t: str) -> None:
    destino = D.CACHE / "m5pp" / f"{t.replace('^', '_')}.json"
    if destino.exists():
        return
    destino.parent.mkdir(parents=True, exist_ok=True)
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{t.replace('^', '%5E')}"
           "?interval=5m&range=60d&includePrePost=true")
    try:
        b = _base._get(url, intentos=4)
    except RuntimeError:
        return
    if b:
        destino.write_bytes(b)


if __name__ == "__main__":
    u = D.universo()
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(bajar, u))
    print("m5pp", len(list((D.CACHE / "m5pp").glob("*.json"))), "de", len(u))
