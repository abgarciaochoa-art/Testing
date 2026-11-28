"""Paneles de 5 minutos (60 días) de todo el S&P 500 con los rasgos diarios del panel de 20 años
(ATR, cierre previo, resultados), para comprobar las estrategias con entrada retrasada."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parent / "tendencia_intradia"))
import diario  # noqa: E402
import paneles  # noqa: E402

CACHE = diario.CACHE


def cargar_todos() -> dict[str, dict]:
    f = CACHE / "m5_todos.npz"
    D = diario.cargar()[["valor", "fecha", "atr", "atr_pct", "precio", "hueco", "resultados", "dolar_vol"]]
    D = D.set_index(["valor", "fecha"])
    out = {}
    for jf in sorted((CACHE / "m5").glob("*.json")):
        tk = jf.stem
        if tk.startswith("_") or tk in ("SPY", "QQQ"):
            continue
        try:
            P = paneles.a_sesion(paneles.leer(jf), 5)
        except Exception:  # noqa: BLE001
            continue
        if len(P["fechas"]) < 20:
            continue
        idx = pd.MultiIndex.from_arrays([[tk] * len(P["fechas"]), pd.to_datetime(P["fechas"])])
        r = D.reindex(idx)
        for k in ("atr", "hueco", "resultados", "dolar_vol"):
            P[k] = r[k].to_numpy()
        P["prev"] = P["O"][:, 0] - P["hueco"] * P["atr"]
        out[tk] = P
    return out


if __name__ == "__main__":
    T = cargar_todos()
    print(len(T), "valores")
    # el "open" diario frente a la apertura de la primera vela de 5 minutos
    D = diario.cargar().set_index(["valor", "fecha"])
    dif = []
    for tk, P in T.items():
        for i, f in enumerate(pd.to_datetime(P["fechas"])):
            if (tk, f) in D.index:
                dif.append((P["O"][i, 0] / D.loc[(tk, f), "precio"] - 1))
    dif = np.array(dif)
    print("apertura 5 min vs diaria: mediana", np.median(np.abs(dif)), "p99", np.percentile(np.abs(dif), 99))
