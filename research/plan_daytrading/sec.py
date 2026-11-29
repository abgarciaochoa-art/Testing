"""Descargas de la SEC (EDGAR) y de Yahoo para el estudio profesional del hueco:

- ``submissions`` de cada empresa del S&P 500 (todas las páginas): formulario, fecha y hora
  de aceptación (UTC) e items de cada 8-K → calendario de noticias corporativas y resultados.
- ``companyconcept`` dei/EntityCommonStockSharesOutstanding: acciones en circulación con la
  fecha en que se presentaron → capitalización point-in-time.
- Yahoo, eventos de split → para pasar los precios ajustados a precios de cada fecha.

La SEC exige un User-Agent identificable; se usa uno genérico del proyecto. Límite: 10
peticiones/s (aquí ~6).

Uso: python research/plan_daytrading/sec.py
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache" / "plan" / "sec"
UA = "IntradayGapStudy research-contact@example.com"
_s = requests.Session()
_s.headers.update({"User-Agent": UA, "Accept-Encoding": "gzip, deflate"})
_lock = threading.Lock()
_ultimo = [0.0]


def _get(url: str, intentos: int = 6) -> bytes | None:
    espera = 2.0
    for _ in range(intentos):
        with _lock:  # ritmo global ≤ ~6 peticiones por segundo
            dt = time.time() - _ultimo[0]
            if dt < 0.16:
                time.sleep(0.16 - dt)
            _ultimo[0] = time.time()
        try:
            r = _s.get(url, timeout=40)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(espera)
        espera *= 2
    return None


def empresas() -> pd.DataFrame:
    sp = pd.read_csv(ROOT / "data" / "seed" / "sp500_constituents.csv")
    sp["valor"] = sp["Symbol"].astype(str).str.replace(".", "-", regex=False)
    sp["cik"] = sp["CIK"].astype(int)
    return sp[["valor", "cik", "GICS Sector", "GICS Sub-Industry"]].rename(
        columns={"GICS Sector": "sector", "GICS Sub-Industry": "subsector"})


def bajar_submissions(cik: int) -> None:
    d = CACHE / "submissions"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{cik}.json"
    if not f.exists():
        b = _get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
        if not b:
            return
        f.write_bytes(b)
    j = json.loads(f.read_text())
    for extra in j.get("filings", {}).get("files", []):
        g = d / extra["name"]
        if not g.exists():
            b = _get(f"https://data.sec.gov/submissions/{extra['name']}")
            if b:
                g.write_bytes(b)


def bajar_acciones(cik: int) -> None:
    d = CACHE / "acciones"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{cik}.json"
    if f.exists():
        return
    b = _get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/dei/"
             "EntityCommonStockSharesOutstanding.json")
    f.write_bytes(b or b"{}")


def bajar_splits(valor: str) -> None:
    import sys
    sys.path.insert(0, str(ROOT / "research" / "bracket_intradia"))
    import descargar as base
    d = CACHE / "splits"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{valor}.json"
    if f.exists():
        return
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{valor}?interval=3mo&range=20y"
           "&events=split")
    try:
        b = base._get(url, intentos=3)
    except RuntimeError:
        b = None
    f.write_bytes(b or b"{}")


if __name__ == "__main__":
    E = empresas()
    ciks = sorted(set(E.cik))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(bajar_submissions, ciks))
        print("submissions", len(list((CACHE / "submissions").glob("*.json"))), flush=True)
        list(ex.map(bajar_acciones, ciks))
        print("acciones", len(list((CACHE / "acciones").glob("*.json"))), flush=True)
        list(ex.map(bajar_splits, E.valor))
        print("splits", len(list((CACHE / "splits").glob("*.json"))), flush=True)
