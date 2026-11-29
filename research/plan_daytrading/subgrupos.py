"""Resultados de la estrategia del hueco por subgrupos, con intervalos de confianza.

Para cada subgrupo: operaciones, operaciones al año, R medio por operación (stop 0,5 ATR,
costes incluidos), IC 95 % por bootstrap de semanas, t agrupada por día, acierto, % de años
positivos y R medio en 2007-2018 y 2019-2026.

Base: huecos al alza > 1 ATR vendidos en corto a la apertura (y, aparte, huecos a la baja
comprados). En la tabla de noticias entran todos los huecos; en el resto, solo los que la
regla operaría (sin resultados).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import diario  # noqa: E402
import laboratorio as L  # noqa: E402
import validacion as V  # noqa: E402


def preparar(lado: int = -1) -> pd.DataFrame:
    H = V.tabla(lado)
    P = L.universo().sort_values(["valor", "fecha"])
    P["rvol_hoy"] = P.groupby("valor").rvol_ayer.shift(-1)
    P["liq_q"] = P.groupby("fecha").dolar_vol.rank(pct=True)
    H = H.merge(P[["valor", "fecha", "rvol_hoy", "liq_q"]], on=["valor", "fecha"], how="left")
    spy = diario.leer(diario.CACHE / "diario" / "SPY.json")
    sma = spy.close.rolling(200).mean().shift()
    reg = pd.Series(np.where(spy.close.shift() > sma, "alcista (SPY > media 200)", "bajista (SPY < media 200)"),
                    index=spy.index)
    H["mercado"] = reg.reindex(H.fecha).to_numpy()
    H["R"] = H["R_0.5"]
    cap = H.capitalizacion / 1e9
    H["tam"] = pd.cut(cap, [0, 10, 50, 200, 1e9], labels=["< 10.000 M$", "10.000–50.000 M$", "50.000–200.000 M$", "> 200.000 M$"])
    H["liquidez"] = pd.cut(H.liq_q, [0, 0.2, 0.4, 0.6, 0.8, 1.0],
                           labels=["Q1 (menos líquidas)", "Q2", "Q3", "Q4", "Q5 (más líquidas)"])
    H["tam_hueco"] = pd.cut(H.hueco.abs(), [1, 1.25, 1.5, 2, 3, 15], labels=["1–1,25", "1,25–1,5", "1,5–2", "2–3", "> 3"])
    H["vix_r"] = pd.cut(H.vix, [0, 15, 20, 25, 35, 200], labels=["< 15", "15–20", "20–25", "25–35", "> 35"])
    H["vol_dia"] = pd.cut(H.rvol_hoy, [0, 1.5, 2.5, 4, 1e9], labels=["< 1,5×", "1,5–2,5×", "2,5–4×", "> 4×"])
    H["dia_semana"] = H.fecha.dt.dayofweek.map(dict(enumerate(["lunes", "martes", "miércoles", "jueves", "viernes"])))
    H["periodo"] = pd.cut(H.anio, [2006, 2009, 2012, 2016, 2019, 2022, 2026],
                          labels=["2007–2009", "2010–2012", "2013–2016", "2017–2019", "2020–2022", "2023–2026"])
    return H


def resumen(g: pd.DataFrame, anios_tot: int) -> dict:
    r = g.R.to_numpy()
    if len(r) < 30:
        return {"ops": len(r)}
    lo, hi = V.bootstrap_media(r, g.semana.to_numpy(), n=1000)
    pdia = g.groupby("fecha").R.mean()
    pa = g.groupby("anio").R.mean()
    return {"ops": len(r), "ops_anio": len(r) / anios_tot, "R": r.mean(), "ic_bajo": lo, "ic_alto": hi,
            "t": pdia.mean() / pdia.std() * np.sqrt(len(pdia)), "acierto": (r > 0).mean(),
            "anios_pos": (pa[pa.index.isin(g.anio.unique())] > 0).mean(),
            "R_2007_2018": g[g.anio <= 2018].R.mean(), "R_2019_2026": g[g.anio >= 2019].R.mean()}


def por(H: pd.DataFrame, col: str) -> pd.DataFrame:
    n_anios = H.anio.nunique()
    filas = []
    for k, g in H.groupby(col, observed=True):
        filas.append({"grupo": col, "valor": str(k), **resumen(g, n_anios)})
    return pd.DataFrame(filas)


def todo(lado: int = -1) -> tuple[pd.DataFrame, pd.DataFrame]:
    H = preparar(lado)
    regla = H[H.noticia != "resultados"]
    partes = [por(H, "noticia")]
    for c in ("tam", "liquidez", "sector", "periodo", "anio", "mercado", "vix_r", "tam_hueco", "vol_dia", "dia_semana"):
        partes.append(por(regla, c))
    tab = pd.concat(partes, ignore_index=True)
    # cruce noticias × capitalización
    cruce = H.groupby(["noticia", "tam"], observed=True).R.agg(["size", "mean"]).reset_index()
    return tab, cruce
