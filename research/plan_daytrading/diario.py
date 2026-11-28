"""Panel diario (2006 → 2026) de los valores actuales del S&P 500 con los rasgos que se conocen
en la apertura, para probar estrategias de apertura a cierre.

Una operación de apertura a cierre con un solo stop se simula sin ambigüedad con la vela diaria:
si el mínimo (largos) toca el stop, se pierde 1R; si no, se gana (cierre − apertura) / R.
Entrada con orden "a la apertura" (subasta) y salida "al cierre" (subasta): ejecutables.

Rasgos (todos con datos hasta la apertura del día):
  atr        ATR de 14 días (hasta ayer)
  hueco      (apertura − cierre de ayer) / ATR
  hi252, hi20, lo20   máximos/mínimos previos (hasta ayer)
  rango_ayer (máximo − mínimo de ayer) / ATR;  pos_ayer: dónde cerró ayer en su rango (0-1)
  ret_ayer   (cierre de ayer − cierre de anteayer) / ATR
  rvol_ayer  volumen de ayer / media de 20 días previos
  nr7        el rango de ayer fue el menor de los 7 últimos
  sma50, sma200 (hasta ayer)
  resultados 1 si hoy es el día de reacción a resultados (presentados antes de abrir hoy o
             después del cierre de ayer)
  vix        cierre del VIX de ayer; spy_hueco: hueco del SPY hoy en su ATR
Resultados del día: oc (cierre − apertura)/ATR, baja (apertura − mínimo)/ATR,
  sube (máximo − apertura)/ATR.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache" / "plan"


def leer(f: Path) -> pd.DataFrame | None:
    try:
        r = json.loads(f.read_text())["chart"]["result"][0]
        q = r["indicators"]["quote"][0]
        d = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                         index=pd.to_datetime(r["timestamp"], unit="s").normalize())
        d = d[~d.index.duplicated(keep="last")].dropna(subset=["open", "high", "low", "close"])
        return d[(d.open > 0) & (d.high >= d.low)]
    except Exception:  # noqa: BLE001
        return None


def rasgos(d: pd.DataFrame) -> pd.DataFrame:
    pc = d.close.shift()
    tr = np.maximum(d.high, pc) - np.minimum(d.low, pc)
    atr = tr.rolling(14).mean().shift()
    rng = d.high - d.low
    f = pd.DataFrame(index=d.index)
    f["precio"] = d.open
    f["atr"] = atr
    f["atr_pct"] = atr / pc
    f["hueco"] = (d.open - pc) / atr
    f["hi252"] = (d.open - d.high.rolling(252).max().shift()) / atr  # >0: abre sobre el máximo de 52 semanas
    f["hi20"] = (d.open - d.high.rolling(20).max().shift()) / atr
    f["lo20"] = (d.open - d.low.rolling(20).min().shift()) / atr
    f["cierre_sobre_hi20_ayer"] = (pc > d.high.rolling(20).max().shift(2)).astype(int)
    f["cierre_bajo_lo20_ayer"] = (pc < d.low.rolling(20).min().shift(2)).astype(int)
    f["rango_ayer"] = rng.shift() / atr
    f["pos_ayer"] = ((d.close - d.low) / rng.replace(0, np.nan)).shift()
    f["ret_ayer"] = (pc - d.close.shift(2)) / atr
    f["rvol_ayer"] = (d.volume / d.volume.rolling(20).mean().shift()).shift()
    f["nr7"] = (rng.shift() <= rng.shift().rolling(7).min()).astype(int)
    f["sobre_sma50"] = np.sign(pc - d.close.rolling(50).mean().shift())
    f["sobre_sma200"] = np.sign(pc - d.close.rolling(200).mean().shift())
    f["ret20"] = (pc / d.close.shift(21) - 1)
    f["oc"] = (d.close - d.open) / atr
    f["baja"] = (d.open - d.low) / atr
    f["sube"] = (d.high - d.open) / atr
    f["dolar_vol"] = (d.close * d.volume).rolling(20).mean().shift()
    return f


def resultados() -> pd.DataFrame:
    e = pd.read_parquet(ROOT / "data" / "external" / "consenso" / "consenso_master.parquet")
    e["report_date"] = pd.to_datetime(e["report_date"])
    e = e.sort_values("report_time").drop_duplicates(["ticker", "report_date"], keep="first")
    return e[["ticker", "report_date", "report_time", "surprise_pct"]]


def construir() -> pd.DataFrame:
    trozos = []
    for f in sorted((CACHE / "diario").glob("*.json")):
        if f.stem.startswith("_") or f.stem in ("SPY", "QQQ"):
            continue
        d = leer(f)
        if d is None or len(d) < 300:
            continue
        r = rasgos(d)
        r["valor"] = f.stem
        trozos.append(r)
    P = pd.concat(trozos).rename_axis("fecha").reset_index()
    # mercado
    spy = rasgos(leer(CACHE / "diario" / "SPY.json"))
    P = P.merge(spy[["hueco", "oc"]].rename(columns={"hueco": "spy_hueco", "oc": "spy_oc"}),
                left_on="fecha", right_index=True, how="left")
    vix = leer(CACHE / "diario" / "_VIX.json")
    P = P.merge(vix["close"].shift().rename("vix"), left_on="fecha", right_index=True, how="left")
    # resultados: día de reacción (hora conocida) o el de mayor hueco entre el día y el siguiente
    e = resultados()
    e["ticker"] = e["ticker"].str.replace(".", "-", regex=False)
    P = P.sort_values(["valor", "fecha"]).reset_index(drop=True)
    P["idx"] = np.arange(len(P))
    clave = P.set_index(["valor", "fecha"])["idx"]
    marca = np.zeros(len(P), dtype=int)
    sorpresa = np.full(len(P), np.nan)
    sig = P.groupby("valor")["idx"].shift(-1)
    for t, rd, hora, sp in e.itertuples(index=False):
        i = clave.get((t, rd))
        if i is None:
            continue
        j = sig.iloc[i]
        if hora == "pre-market" or pd.isna(j):
            k = i
        elif hora == "post-market":
            k = int(j)
        else:
            k = i if abs(P.hueco.iloc[i]) >= abs(P.hueco.iloc[int(j)]) else int(j)
        marca[k] = 1
        sorpresa[k] = sp
    P["resultados"] = marca
    P["sorpresa"] = sorpresa
    P = P.drop(columns="idx")
    P = P[np.isfinite(P.atr) & (P.atr > 0) & np.isfinite(P.oc) & (P.fecha >= "2007-06-01")]
    return P


def cargar() -> pd.DataFrame:
    f = CACHE / "panel_diario.parquet"
    if not f.exists():
        construir().to_parquet(f)
    return pd.read_parquet(f)


if __name__ == "__main__":
    P = cargar()
    print(P.shape, P.fecha.min(), P.fecha.max(), P.valor.nunique(), "días de resultados:", P.resultados.sum())
    print(P.describe().T.round(3).to_string())
