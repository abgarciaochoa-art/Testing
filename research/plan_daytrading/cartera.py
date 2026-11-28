"""Plan principal como cartera diaria: vender en corto a la apertura las acciones del S&P 500 que
abren con un hueco al alza de más de 1 ATR sin resultados ese día, stop a 0,5 ATR por encima de
la apertura y cierre al final de la sesión. Como mucho N operaciones al día (los huecos mayores).

Uso: python research/plan_daytrading/cartera.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import laboratorio as L  # noqa: E402


def operaciones(P: pd.DataFrame, hueco_min: float = 1.0, hueco_max: float = 15.0, f: float = 0.5,
                max_dia: int = 5, coste: float = 1e-4, desliz: float = 1e-4) -> pd.DataFrame:
    g = P[(P.hueco > hueco_min) & (P.hueco <= hueco_max) & (P.resultados == 0)].copy()
    g = g.sort_values(["fecha", "hueco"], ascending=[True, False]).groupby("fecha").head(max_dia)
    L.COSTE, L.DESLIZ = coste, desliz
    g["R"] = L.resultado_R(g, -1, f)
    L.COSTE, L.DESLIZ = 1e-4, 1e-4
    return g[["fecha", "valor", "hueco", "precio", "atr", "R"]]


def resumen(ops: pd.DataFrame, P: pd.DataFrame, riesgo: float = 0.0025) -> dict:
    cal = pd.Index(sorted(P.fecha.unique()))
    cal = cal[(cal >= ops.fecha.min()) & (cal <= ops.fecha.max())]
    dia = ops.groupby("fecha").R.sum().reindex(cal).fillna(0)
    cum = dia.cumsum()
    dd = (cum - cum.cummax()).min()
    anio = dia.groupby(dia.index.year).sum()
    mes = dia.groupby(dia.index.to_period("M")).sum()
    return {"ops": len(ops), "ops_dia": len(ops) / len(cal), "R_op": ops.R.mean(),
            "acierto": (ops.R > 0).mean(), "R_anio": dia.mean() * 252,
            "pct_anio": 100 * riesgo * dia.mean() * 252,
            "sharpe": dia.mean() / dia.std() * np.sqrt(252), "peor_caida_R": dd,
            "peor_caida_pct": 100 * riesgo * dd, "anios_pos": (anio > 0).mean(),
            "meses_pos": (mes > 0).mean(), "peor_anio_R": anio.min(), "peor_mes_R": mes.min()}


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    P = L.universo()
    filas = {}
    for maxd in (3, 5, 10, 99):
        for desde in ("2007", "2019"):
            o = operaciones(P, max_dia=maxd)
            o = o[o.fecha >= desde]
            filas[f"máx {maxd}/día desde {desde}"] = resumen(o, P)
    for c, s in ((3e-4, 5e-4), (5e-4, 10e-4)):
        o = operaciones(P, max_dia=5, coste=c, desliz=s)
        filas[f"máx 5/día, coste {c * 1e4:.0f}+{s * 1e4:.0f} pb"] = resumen(o, P)
    o = operaciones(P, hueco_min=1.5, max_dia=5)
    filas["hueco > 1,5 ATR, máx 5/día"] = resumen(o, P)
    df = pd.DataFrame(filas).T
    print(df.round(3).to_string())
    o = operaciones(P, max_dia=5)
    o.to_csv(AQUI / "resultados" / "operaciones_hueco.csv", index=False, float_format="%.4f")
    a = o.groupby(o.fecha.dt.year).R.agg(["size", "mean", "sum"])
    print(a.round(2).T.to_string())
    df.to_csv(AQUI / "resultados" / "cartera.csv", float_format="%.4f")
