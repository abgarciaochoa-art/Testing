"""Puntuación de calidad del hueco, aprendida SOLO con 2007-2018 y aplicada a 2019-2026.

1. Con 2007-2018 se eligen los rasgos con efecto claro (|t| > 2 entre su tercio alto y bajo) y
   su signo, y se fijan su media y desviación. Puntuación = suma de rasgos estandarizados
   (recortados a ±3) por su signo.
2. En 2019-2026, sin tocar nada: R por tercio de puntuación y cartera de las 5 mejores
   puntuaciones del día frente a la cartera de los 5 huecos mayores.
3. Lista de comprobación a mano: los 8 rasgos más estables con umbrales de terciles de
   2007-2018; un punto por cada uno que esté en el lado bueno.

Uso: python research/plan_daytrading/puntuacion.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import eventos  # noqa: E402
import inteligencia as I  # noqa: E402
import laboratorio as L  # noqa: E402
import validacion as V  # noqa: E402

OUT = I.OUT


def aprender(H: pd.DataFrame) -> dict:
    X = H[I.RASGOS].astype(float)
    mu, sd = X.mean(), X.std().replace(0, 1)
    Z = ((X - mu) / sd).clip(-3, 3).fillna(0)
    pesos, t = {}, {}
    for r in I.RASGOS:
        a, b = Z[r].quantile([1 / 3, 2 / 3])
        alto, bajo = H.R[Z[r] >= b], H.R[Z[r] <= a]
        dif = alto.mean() - bajo.mean()
        se = np.sqrt(alto.var() / len(alto) + bajo.var() / len(bajo))
        t[r] = dif / se
        if abs(dif / se) > 2:
            pesos[r] = float(np.sign(dif))
    return {"mu": mu.to_dict(), "sd": sd.to_dict(), "pesos": pesos, "t": t}


def puntuar(H: pd.DataFrame, m: dict) -> pd.Series:
    X = H[I.RASGOS].astype(float)
    Z = ((X - pd.Series(m["mu"])) / pd.Series(m["sd"])).clip(-3, 3).fillna(0)
    return sum(Z[r] * w for r, w in m["pesos"].items())


def cartera(g: pd.DataFrame, cal: pd.Index, clave: str, k: int = 5, riesgo: float = 0.0025) -> dict:
    g = g.sort_values(["fecha", clave], ascending=[True, False]).groupby("fecha").head(k)
    dia = g.groupby("fecha").R.sum().reindex(cal).fillna(0)
    cum = dia.cumsum()
    anio = dia.groupby(dia.index.year).sum()
    return {"ops_dia": len(g) / len(cal), "R_op": g.R.mean(), "pct_anio": 100 * riesgo * dia.mean() * 252,
            "sharpe": dia.mean() / dia.std() * np.sqrt(252), "peor_caida_pct": 100 * riesgo * (cum - cum.cummax()).min(),
            "anual_R": {int(a): round(float(v), 1) for a, v in anio.items()}}


def lista(H_tr: pd.DataFrame, m: dict, n: int = 8) -> list[dict]:
    """Umbrales de tercil (2007-2018) de los rasgos más fuertes, para usar a mano."""
    orden = sorted(m["pesos"], key=lambda r: -abs(m["t"][r]))[:n]
    reglas = []
    for r in orden:
        a, b = H_tr[r].quantile([1 / 3, 2 / 3])
        if m["pesos"][r] > 0:
            reglas.append({"rasgo": r, "condicion": ">=", "umbral": float(b)})
        else:
            reglas.append({"rasgo": r, "condicion": "<=", "umbral": float(a)})
    return reglas


def puntos(H: pd.DataFrame, reglas: list[dict]) -> pd.Series:
    p = pd.Series(0, index=H.index)
    for r in reglas:
        x = H[r["rasgo"]]
        p += ((x >= r["umbral"]) if r["condicion"] == ">=" else (x <= r["umbral"])).astype(int)
    return p


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    H = pd.read_parquet(eventos.diario.CACHE / "huecos_inteligencia.parquet")
    tr, te = H[H.anio <= 2018].copy(), H[H.anio >= 2019].copy()
    m = aprender(tr)
    te["punt"] = puntuar(te, m)
    te["tercio"] = pd.qcut(te.punt, 3, labels=["bajo", "medio", "alto"])
    por_tercio = []
    for k, g in te.groupby("tercio", observed=True):
        lo, hi = V.bootstrap_media(g.R.to_numpy(), g.semana.to_numpy())
        por_tercio.append({"tercio": k, "ops": len(g), "R": g.R.mean(), "ic_bajo": lo, "ic_alto": hi,
                           "acierto": (g.R > 0).mean()})
    print(pd.DataFrame(por_tercio).round(3).to_string())
    P = L.universo()
    cal = pd.Index(sorted(P.fecha.unique()))
    cal = cal[cal >= "2019-01-01"]
    te["abs"] = te.hueco
    c_hueco = cartera(te, cal, "abs")
    c_punt = cartera(te, cal, "punt")
    c_punt3 = cartera(te[te.tercio == "alto"], cal, "punt")
    print("cartera 5 mayores huecos:", {k: v for k, v in c_hueco.items() if k != "anual_R"}, c_hueco["anual_R"])
    print("cartera 5 mejores puntuaciones:", {k: v for k, v in c_punt.items() if k != "anual_R"}, c_punt["anual_R"])
    print("solo tercio alto (máx 5):", {k: v for k, v in c_punt3.items() if k != "anual_R"}, c_punt3["anual_R"])
    reglas = lista(tr, m)
    te["puntos"] = puntos(te, reglas)
    pp = te.groupby("puntos").R.agg(["size", "mean"])
    print(reglas)
    print(pp.round(3).T.to_string())
    res = {"modelo": {"pesos": m["pesos"], "t": {k: float(v) for k, v in m["t"].items()}},
           "por_tercio_2019": pd.DataFrame(por_tercio).round(4).astype({"tercio": str}).to_dict("records"),
           "cartera_hueco_2019": c_hueco, "cartera_puntuacion_2019": c_punt, "cartera_tercio_alto_2019": c_punt3,
           "lista": reglas, "por_puntos_2019": pp.reset_index().round(4).to_dict("records"),
           "mu": m["mu"], "sd": m["sd"]}
    (OUT / "puntuacion.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
