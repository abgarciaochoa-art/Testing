"""Escáner del hueco al alza (S&P 500). Pensado para ejecutarse a las 9:20 de Nueva York
(15:20 en España), antes de la subasta de apertura.

Qué hace:
  1. Datos diarios de 1 año de los ~500 valores (Yahoo; se guardan por fecha para no repetir).
  2. Último precio del premercado de cada valor → hueco indicado = (precio − cierre de ayer)/ATR.
  3. Para los candidatos (hueco indicado ≥ 0,8 ATR) consulta la SEC: si hay un 8-K de
     resultados (2.02) o de fusiones/contratos (1.01, 1.02, 2.01) desde las 16:00 de ayer, lo
     descarta.
  4. Calcula la puntuación de calidad (pesos aprendidos con 2007-2018) y la lista de 8 puntos.
  5. Imprime la lista ordenada con el precio límite de la orden de apertura (cierre de ayer +
     1 ATR: solo se ejecuta si la apertura llega a 1 ATR de hueco), la distancia del stop y
     el número de acciones para el riesgo elegido.

Uso:
  python escaner.py --cuenta 25000 --riesgo 0.0025            (en directo, antes de abrir)
  python escaner.py --fecha 2026-11-30 --cuenta 25000         (repaso de un día pasado: usa la
                                                               apertura real en vez del premercado)

Requisitos: Python 3.10+, pandas, numpy, requests. La SEC exige un User-Agent con un correo de
contacto: cámbialo en SEC_UA por el tuyo.

AVISO: herramienta de investigación. No es una recomendación de inversión; pruébala primero
en simulado.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

AQUI = Path(__file__).resolve().parent
CACHE = AQUI / "cache"
SEC_UA = "EscanerHueco tu-correo@ejemplo.com"  # pon aquí tu nombre y correo (lo exige la SEC)
YH = requests.Session()
YH.headers["User-Agent"] = "Mozilla/5.0"
SEC = requests.Session()
SEC.headers["User-Agent"] = SEC_UA
NY = "America/New_York"


def _get(s: requests.Session, url: str, intentos: int = 4) -> dict | None:
    for k in range(intentos):
        try:
            r = s.get(url, timeout=20)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except (requests.RequestException, ValueError):
            pass
        time.sleep(1.5 * (k + 1))
    return None


def universo() -> pd.DataFrame:
    f = AQUI / "sp500.csv"
    return pd.read_csv(f)  # columnas: valor, cik, sector


def diario(tk: str, dia: str) -> pd.DataFrame | None:
    f = CACHE / dia / f"{tk}.json"
    if f.exists():
        j = json.loads(f.read_text())
    else:
        j = _get(YH, f"https://query1.finance.yahoo.com/v8/finance/chart/{tk.replace('^', '%5E')}"
                     "?interval=1d&range=1y")
        if j is None:
            return None
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(j))
    try:
        r = j["chart"]["result"][0]
        q = r["indicators"]["quote"][0]
        d = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                         index=pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(NY).normalize().tz_localize(None))
        return d[~d.index.duplicated(keep="last")].dropna()
    except (KeyError, IndexError, TypeError):
        return None


def premercado(tk: str) -> float | None:
    j = _get(YH, f"https://query1.finance.yahoo.com/v8/finance/chart/{tk}?interval=1m&range=1d&includePrePost=true")
    try:
        r = j["chart"]["result"][0]
        c = [x for x in r["indicators"]["quote"][0]["close"] if x is not None]
        return float(c[-1]) if c else None
    except (TypeError, KeyError, IndexError):
        return None


def rasgos(d: pd.DataFrame, hoy: pd.Timestamp, precio_ap: float) -> dict | None:
    d = d[d.index < hoy]
    if len(d) < 60:
        return None
    pc = d.close.shift()
    tr = np.maximum(d.high, pc) - np.minimum(d.low, pc)
    atr = tr.rolling(14).mean().iloc[-1]
    prev = d.close.iloc[-1]
    rng = d.high - d.low
    sma200 = d.close.rolling(200).mean().iloc[-1] if len(d) >= 200 else np.nan
    return {"prev": prev, "atr": atr, "atr_pct": atr / prev, "precio": precio_ap,
            "hueco": (precio_ap - prev) / atr,
            "ret_ayer": (prev - d.close.iloc[-2]) / atr,
            "ret5": prev / d.close.iloc[-6] - 1, "ret20": prev / d.close.iloc[-21] - 1,
            "dist_max52": (precio_ap - d.high.iloc[-252:].max()) / atr,
            "rvol_ayer": d.volume.iloc[-1] / d.volume.iloc[-21:-1].mean(),
            "pos_ayer": (d.close.iloc[-1] - d.low.iloc[-1]) / max(rng.iloc[-1], 1e-9),
            "rango_ayer": rng.iloc[-1] / atr,
            "hueco_ayer": float((d.open.iloc[-1] - d.close.iloc[-2]) / atr > 0.5),
            "dolar_vol": (d.close * d.volume).iloc[-20:].mean(), "sma200": sma200}


def noticias_sec(cik: int, desde: pd.Timestamp) -> tuple[str, float]:
    """Categoría del 8-K más relevante desde ``desde`` (hora de NY) y días desde los
    últimos resultados."""
    j = _get(SEC, f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json")
    if not j:
        return "sin datos SEC", np.nan
    r = pd.DataFrame(j["filings"]["recent"])
    r = r[r.form.isin(["8-K", "8-K/A"])].copy()
    r["hora"] = pd.to_datetime(r.acceptanceDateTime, utc=True).dt.tz_convert(NY).dt.tz_localize(None)
    res = r[r["items"].str.contains("2.02", na=False)]
    dias = (desde - res.hora.max()).days if len(res) else np.nan
    x = r[r.hora > desde]
    its = set(",".join(x["items"].fillna("")).split(","))
    if "2.02" in its:
        return "resultados", 0
    if its & {"1.01", "1.02", "2.01"}:
        return "fusiones/contratos", dias
    if its - {"", "5.07", "5.08", "9.01"}:
        return "otra noticia", dias
    return "sin 8-K", dias


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fecha", help="repasar un día pasado (AAAA-MM-DD) con su apertura real")
    ap.add_argument("--cuenta", type=float, default=25000)
    ap.add_argument("--riesgo", type=float, default=0.0025)
    ap.add_argument("--max", type=int, default=5)
    a = ap.parse_args()
    hoy = pd.Timestamp(a.fecha) if a.fecha else pd.Timestamp(datetime.now()).normalize()
    U = universo()
    dia = hoy.strftime("%Y-%m-%d")
    with ThreadPoolExecutor(6) as ex:
        D = dict(zip(U.valor, ex.map(lambda t: diario(t, dia), U.valor), strict=True))
    spy = diario("SPY", dia)
    vix = diario("^VIX", dia)
    # precio de apertura: real (repaso) o último del premercado (en directo)
    if a.fecha:
        ap_px = {t: (d.loc[hoy, "open"] if d is not None and hoy in d.index else None) for t, d in D.items()}
        spy_px = spy.loc[hoy, "open"]
    else:
        with ThreadPoolExecutor(6) as ex:
            ap_px = dict(zip(U.valor, ex.map(premercado, U.valor), strict=True))
        spy_px = premercado("SPY")
    filas = []
    for t, d in D.items():
        if d is None or ap_px.get(t) is None:
            continue
        f = rasgos(d, hoy, ap_px[t])
        if f:
            f["valor"] = t
            filas.append(f)
    T = pd.DataFrame(filas).merge(U, on="valor", how="left")
    T = T[(T.prev >= 5) & (T.dolar_vol >= 20e6)]
    T["liq_q"] = T.dolar_vol.rank(pct=True)
    s = rasgos(spy, hoy, spy_px)
    T["spy_hueco"] = s["hueco"]
    T["mercado_alcista"] = float(s["prev"] > s["sma200"])
    T["vix"] = vix[vix.index < hoy].close.iloc[-1]
    T["relativo"] = T.hueco - T.spy_hueco
    cand = T[T.hueco >= 0.8].copy()
    cand["n_huecos_dia"] = (T.hueco >= 1).sum() - 1
    cand["n_huecos_sector"] = cand.sector.map(T[T.hueco >= 1].sector.value_counts()).fillna(1) - 1
    ayer = D["AAPL"][D["AAPL"].index < hoy].index[-1] if D.get("AAPL") is not None else hoy - timedelta(days=1)
    desde = ayer + pd.Timedelta(hours=16)
    nots = [noticias_sec(c, desde) if pd.notna(c) else ("sin datos SEC", np.nan) for c in cand.cik]
    cand["noticia"] = [n for n, _ in nots]
    cand["dias_resultados"] = [x for _, x in nots]
    cand["noticia_8k"] = (cand.noticia == "otra noticia").astype(float)
    cand["capitalizacion"] = np.nan
    m = json.loads((AQUI / "modelo.json").read_text())
    X = cand[list(m["mu"])].astype(float)
    Z = ((X - pd.Series(m["mu"])) / pd.Series(m["sd"])).clip(-3, 3).fillna(0)
    cand["puntuacion"] = sum(Z[r] * w for r, w in m["pesos"].items())
    pts = 0
    for r in m["lista"]:
        x = cand[r["rasgo"]]
        pts = pts + ((x >= r["umbral"]) if r["condicion"] == ">=" else (x <= r["umbral"])).astype(int)
    cand["puntos"] = pts
    cand["limite_apertura"] = (cand.prev + cand.atr).round(2)
    cand["stop_dist"] = (0.5 * cand.atr).round(2)
    cand["acciones"] = np.floor(a.cuenta * a.riesgo / (0.5 * cand.atr)).astype(int)
    cand["operar"] = (cand.hueco >= 1) & ~cand.noticia.isin(["resultados", "fusiones/contratos"])
    cols = ["valor", "sector", "prev", "precio", "hueco", "noticia", "puntuacion", "puntos",
            "limite_apertura", "stop_dist", "acciones", "operar"]
    out = cand.sort_values(["operar", "hueco"], ascending=[False, False])[cols]
    pd.set_option("display.width", 200)
    print(f"\nEscáner del {dia} · {'apertura real' if a.fecha else 'premercado'} · SPY {s['hueco']:+.2f} ATR · VIX {T.vix.iloc[0]:.1f}")
    print(out.round(2).to_string(index=False))
    sel = out[out.operar].head(a.max)
    print(f"\nA operar (máximo {a.max}): {', '.join(sel.valor) if len(sel) else 'ninguno'}")
    print("Orden: venta en corto LIMITADA A LA APERTURA (LOO) al precio 'limite_apertura'; stop a "
          "'stop_dist' por encima del precio de ejecución; salida a las 10:00 o al cierre.")
    out.to_csv(AQUI / f"escaner_{dia}.csv", index=False)


if __name__ == "__main__":
    main()
