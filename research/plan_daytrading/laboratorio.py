"""Laboratorio de estrategias de apertura a cierre en el S&P 500 (2007-2026).

Cada estrategia es una condición conocida en la apertura y una dirección. Se entra a la
apertura, stop a f·ATR (o sin stop) y salida al cierre. Costes: 0,01 % por lado + 0,01 % de
deslizamiento si salta el stop (valores líquidos, órdenes de subasta en apertura y cierre).
Universo: precio ≥ 5 $ y volumen medio ≥ 20 M$/día.

Uso: python research/plan_daytrading/laboratorio.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import diario  # noqa: E402

OUT = AQUI / "resultados"
OUT.mkdir(exist_ok=True)
COSTE, DESLIZ = 1e-4, 1e-4
TRAMOS = [("2007-2012", "2007", "2012"), ("2013-2018", "2013", "2018"),
          ("2019-2022", "2019", "2022"), ("2023-2026", "2023", "2026")]


def universo() -> pd.DataFrame:
    P = diario.cargar()
    ok = (P.precio >= 5) & (P.dolar_vol >= 20e6) & (P.hueco.abs() <= 15) & (P.oc.abs() <= 15) \
        & (P.baja <= 20) & (P.sube <= 20)
    P = P[ok].copy()
    P["baja"] = P.baja.clip(lower=0)
    return P


def resultado_R(g: pd.DataFrame, d: int, f: float | None) -> np.ndarray:
    """R neto por operación (f=None: en ATR, sin stop)."""
    oc = d * g.oc.to_numpy()
    contra = (g.baja if d > 0 else g.sube).to_numpy()
    if f is None:
        coste = 2 * COSTE / g.atr_pct.to_numpy()
        return oc - coste
    salta = contra >= f
    r = np.where(salta, -1.0, oc / f)
    coste = (2 * COSTE + DESLIZ * salta) / (g.atr_pct.to_numpy() * f)
    return r - coste


def evaluar(P: pd.DataFrame, nombre: str, mask: pd.Series, d: int) -> list[dict]:
    g = P[mask]
    filas = []
    if len(g) < 100:
        return filas
    anios = g.fecha.dt.year
    for f in (None, 0.25, 0.5, 1.0):
        r = resultado_R(g, d, f)
        s = pd.Series(r, index=g.index)
        pdia = s.groupby(g.fecha).mean()
        por_anio = s.groupby(anios).mean()
        fila = {"estrategia": nombre, "lado": "largo" if d > 0 else "corto",
                "stop": "sin stop (ATR)" if f is None else f"{f} ATR", "ops": len(g),
                "ops_anio": len(g) / P.fecha.dt.year.nunique(), "R": r.mean(),
                "acierto": (r > 0).mean(),
                "t": pdia.mean() / pdia.std() * np.sqrt(len(pdia)) if len(pdia) > 2 else np.nan,
                "anios_pos": (por_anio > 0).mean()}
        for tn, a, b in TRAMOS:
            m = (anios >= int(a)) & (anios <= int(b))
            fila[tn] = s[m.to_numpy()].mean() if m.sum() > 20 else np.nan
        filas.append(fila)
    return filas


def estrategias(P: pd.DataFrame) -> list[tuple[str, pd.Series, int]]:
    hz = P.hueco
    E = [
        ("Todos (referencia)", pd.Series(True, index=P.index), 1),
        ("Todos (referencia)", pd.Series(True, index=P.index), -1),
        # máximos y momento
        ("Abre sobre el máximo de 52 semanas", P.hi252 > 0, 1),
        ("Abre sobre máx. 52 sem. con hueco > 0,5 ATR", (P.hi252 > 0) & (hz > 0.5), 1),
        ("Abre sobre máx. 52 sem. y volumen ayer ≥ 1,5×", (P.hi252 > 0) & (P.rvol_ayer >= 1.5), 1),
        ("Ayer cerró sobre el máx. de 20 días con volumen ≥ 2×", (P.cierre_sobre_hi20_ayer == 1) & (P.rvol_ayer >= 2), 1),
        ("Ayer cerró bajo el mín. de 20 días con volumen ≥ 2×", (P.cierre_bajo_lo20_ayer == 1) & (P.rvol_ayer >= 2), -1),
        ("Cierre fuerte ayer (10 % alto, rango ≥ 1,5 ATR, vol ≥ 1,5×)", (P.pos_ayer >= 0.9) & (P.rango_ayer >= 1.5) & (P.rvol_ayer >= 1.5), 1),
        ("Cierre débil ayer (10 % bajo, rango ≥ 1,5 ATR, vol ≥ 1,5×)", (P.pos_ayer <= 0.1) & (P.rango_ayer >= 1.5) & (P.rvol_ayer >= 1.5), -1),
        ("Momento de 1 mes > +15 % y sobre la media de 50", (P.ret20 > 0.15) & (P.sobre_sma50 > 0), 1),
        # huecos
        ("Hueco al alza > 1 ATR: seguir", hz > 1, 1),
        ("Hueco al alza > 1 ATR: contra", hz > 1, -1),
        ("Hueco a la baja > 1 ATR: seguir", hz < -1, -1),
        ("Hueco a la baja > 1 ATR: contra", hz < -1, 1),
        # resultados
        ("Resultados, hueco al alza > 0,5 ATR: seguir", (P.resultados == 1) & (hz > 0.5), 1),
        ("Resultados, hueco al alza > 0,5 ATR: contra", (P.resultados == 1) & (hz > 0.5), -1),
        ("Resultados, hueco a la baja > 0,5 ATR: seguir", (P.resultados == 1) & (hz < -0.5), -1),
        ("Resultados, hueco a la baja > 0,5 ATR: contra", (P.resultados == 1) & (hz < -0.5), 1),
        ("Resultados, hueco ≥ 0,5 al alza y sorpresa positiva", (P.resultados == 1) & (hz > 0.5) & (P.sorpresa > 0), 1),
        ("Resultados, hueco ≥ 0,5 a la baja y sorpresa negativa", (P.resultados == 1) & (hz < -0.5) & (P.sorpresa < 0), -1),
        # compresión de volatilidad
        ("Rango estrecho ayer (NR7) y hueco al alza > 0,25", (P.nr7 == 1) & (hz > 0.25), 1),
        ("Rango estrecho ayer (NR7) y hueco a la baja > 0,25", (P.nr7 == 1) & (hz < -0.25), -1),
        # reversión
        ("Caída ayer > 2,5 ATR en tendencia alcista: comprar", (P.ret_ayer < -2.5) & (P.sobre_sma200 > 0), 1),
        ("Subida ayer > 2,5 ATR: vender", P.ret_ayer > 2.5, -1),
        # régimen de volatilidad
        ("Todos con VIX > 25", P.vix > 25, 1),
        ("Todos con VIX > 25", P.vix > 25, -1),
    ]
    return E


def main() -> pd.DataFrame:
    P = universo()
    filas = []
    for nombre, mask, d in estrategias(P):
        filas += evaluar(P, nombre, mask.fillna(False), d)
    df = pd.DataFrame(filas)
    df.to_csv(OUT / "laboratorio.csv", index=False, float_format="%.4f")
    return df


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    pd.set_option("display.max_rows", 300)
    pd.set_option("display.max_colwidth", 60)
    df = main()
    for st in ("sin stop (ATR)", "0.5 ATR"):
        print(f"\n===== {st}")
        print(df[df.stop == st].drop(columns="stop").round(3).to_string(index=False))
