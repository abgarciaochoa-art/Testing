"""¿Qué información disponible ANTES de abrir separa los huecos que se devuelven de los que
siguen? (huecos al alza > 1 ATR sin resultados, 2007-2026, corto a la apertura, stop 0,5 ATR).

Rasgos (todos conocidos a las 9:30):
  hueco, spy_hueco, relativo        tamaño del hueco, hueco del mercado, hueco propio (resta)
  n_huecos_dia, n_huecos_sector     cuántas acciones del S&P 500 (y de su sector) abren > 1 ATR
  ret_ayer, ret5, ret20             recorrido previo (ayer en ATR; 5 y 20 días en %)
  dist_max52                        apertura frente al máximo de 52 semanas (en ATR)
  rvol_ayer, pos_ayer, rango_ayer   atención y forma de la vela de ayer
  hueco_ayer                        ayer también abrió al alza (> 0,5 ATR)
  dias_resultados                   días naturales desde los últimos resultados (8-K 2.02)
  noticia_8k                        hubo un 8-K no rutinario antes de abrir
  atr_pct, precio, liq_q, capitalizacion, vix, tendencia del mercado

Métodos:
  1. Quintiles de cada rasgo con IC por bootstrap de semanas y estabilidad 2007-18 / 2019-26.
  2. 200 particiones aleatorias de semanas: en entrenamiento se eligen los rasgos con efecto
     claro (|t| > 2 entre el tercio alto y el bajo) y su signo; se puntúa cada operación de
     prueba con la suma de sus rasgos estandarizados; se mide el R del tercio mejor puntuado
     en prueba frente al total. Igual con un modelo de árboles (50 particiones).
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
import laboratorio as L  # noqa: E402
import sec  # noqa: E402
import subgrupos as SG  # noqa: E402
import validacion as V  # noqa: E402

OUT = AQUI / "resultados" / "inteligencia"
OUT.mkdir(parents=True, exist_ok=True)
RASGOS = ["hueco", "spy_hueco", "relativo", "n_huecos_dia", "n_huecos_sector", "ret_ayer", "ret5",
          "ret20", "dist_max52", "rvol_ayer", "pos_ayer", "rango_ayer", "hueco_ayer",
          "dias_resultados", "noticia_8k", "atr_pct", "precio", "liq_q", "capitalizacion", "vix",
          "mercado_alcista"]


def tabla() -> pd.DataFrame:
    H = SG.preparar(-1)
    H = H[H.noticia != "resultados"].copy()
    P = L.universo().merge(sec.empresas()[["valor", "sector"]], on="valor", how="left")
    P = P.sort_values(["valor", "fecha"])
    P["prev"] = P.precio - P.hueco * P.atr
    P["ret5"] = P.groupby("valor").prev.transform(lambda s: s / s.shift(5) - 1)
    P["hueco_ayer"] = (P.groupby("valor").hueco.shift(1) > 0.5).astype(float)
    up = P[P.hueco > 1]
    n_dia = up.groupby("fecha").size()
    n_sec = up.groupby(["fecha", "sector"]).size()
    H = H.merge(P[["valor", "fecha", "ret5", "hueco_ayer"]], on=["valor", "fecha"], how="left")
    H["n_huecos_dia"] = H.fecha.map(n_dia).fillna(0) - 1
    H["n_huecos_sector"] = [n_sec.get((f, s), 1) - 1 for f, s in zip(H.fecha, H.sector, strict=True)]
    H["relativo"] = H.hueco - H.spy_hueco
    H["dist_max52"] = H.hi252
    H["noticia_8k"] = H.noticia.isin(["otra noticia", "directivos", "fusiones/contratos"]).astype(float)
    H["mercado_alcista"] = H.mercado.str.startswith("alcista").astype(float)
    # días desde los últimos resultados (8-K 2.02)
    E = eventos.ochok()
    E = E[E["items"].str.contains("2.02")]
    E["dia"] = E.hora.dt.normalize()
    ult = []
    por = {c: np.sort(g.dia.to_numpy()) for c, g in E.groupby("cik")}
    for c, f in zip(H.cik, H.fecha, strict=True):
        d = por.get(c)
        if d is None:
            ult.append(np.nan)
            continue
        k = np.searchsorted(d, np.datetime64(f), side="left") - 1
        ult.append((f - pd.Timestamp(d[k])).days if k >= 0 else np.nan)
    H["dias_resultados"] = ult
    return H


def quintiles(H: pd.DataFrame) -> pd.DataFrame:
    filas = []
    for r in RASGOS:
        x = H[r]
        if x.nunique() <= 2:
            grupos = x
            etqs = {v: f"= {v:g}" for v in x.dropna().unique()}
        else:
            grupos = pd.qcut(x.rank(method="first"), 5, labels=False)
            etqs = None
        for q, g in H.groupby(grupos):
            if len(g) < 50:
                continue
            lo, hi = V.bootstrap_media(g.R.to_numpy(), g.semana.to_numpy(), n=800)
            filas.append({"rasgo": r, "q": int(q) + 1 if etqs is None else etqs[q],
                          "desde": g[r].min(), "hasta": g[r].max(), "ops": len(g), "R": g.R.mean(),
                          "ic_bajo": lo, "ic_alto": hi,
                          "R_2007_2018": g[g.anio <= 2018].R.mean(), "R_2019_2026": g[g.anio >= 2019].R.mean()})
    return pd.DataFrame(filas)


def puntuacion_oos(H: pd.DataFrame, n: int = 200) -> tuple[pd.DataFrame, pd.Series]:
    """Selección de rasgos y puntuación en entrenamiento; medición en prueba."""
    rng = np.random.default_rng(7)
    semanas = H.semana.unique()
    X = H[RASGOS].astype(float)
    filas, elegidos = [], []
    for _ in range(n):
        tr_sem = set(semanas[rng.random(len(semanas)) < 0.5])
        tr = H.semana.isin(tr_sem).to_numpy()
        te = ~tr
        mu = X[tr].mean()
        sd = X[tr].std().replace(0, 1)
        Z = ((X - mu) / sd).clip(-3, 3).fillna(0)
        pesos = {}
        for r in RASGOS:
            z = Z.loc[tr, r]
            y = H.loc[tr, "R"]
            a, b = z.quantile([1 / 3, 2 / 3])
            alto, bajo = y[z >= b], y[z <= a]
            if len(alto) < 100 or len(bajo) < 100:
                continue
            dif = alto.mean() - bajo.mean()
            se = np.sqrt(alto.var() / len(alto) + bajo.var() / len(bajo))
            if abs(dif / se) > 2:
                pesos[r] = np.sign(dif)
        elegidos += list(pesos)
        if not pesos:
            continue
        s = sum(Z[r] * w for r, w in pesos.items())
        st, yt = s[te], H.R[te]
        corte = st.quantile(2 / 3)
        corte_b = st.quantile(1 / 3)
        filas.append({"rasgos": len(pesos), "R_test_todos": yt.mean(), "R_test_tercio_alto": yt[st >= corte].mean(),
                      "R_test_tercio_bajo": yt[st <= corte_b].mean()})
    frec = pd.Series(elegidos).value_counts() / n
    return pd.DataFrame(filas), frec


def arboles_oos(H: pd.DataFrame, n: int = 50) -> pd.DataFrame:
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(11)
    semanas = H.semana.unique()
    X = H[RASGOS].astype(float)
    y = H.R.clip(-1.5, 4)
    filas = []
    for _ in range(n):
        tr = H.semana.isin(set(semanas[rng.random(len(semanas)) < 0.5])).to_numpy()
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.03, max_leaf_nodes=8,
                                          min_samples_leaf=200, l2_regularization=1.0)
        m.fit(X[tr], y[tr])
        p = pd.Series(m.predict(X[~tr]), index=H.index[~tr])
        yt = H.R[~tr]
        filas.append({"R_test_todos": yt.mean(), "R_test_tercio_alto": yt[p >= p.quantile(2 / 3)].mean(),
                      "R_test_tercio_bajo": yt[p <= p.quantile(1 / 3)].mean()})
    return pd.DataFrame(filas)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    H = tabla()
    H.to_parquet(eventos.diario.CACHE / "huecos_inteligencia.parquet")
    Q = quintiles(H)
    Q.to_csv(OUT / "quintiles.csv", index=False, float_format="%.4f")
    print(Q.pivot_table(index="rasgo", columns="q", values="R").round(3).to_string())
    S, frec = puntuacion_oos(H)
    A = arboles_oos(H)
    S.to_csv(OUT / "puntuacion_oos.csv", index=False, float_format="%.4f")
    A.to_csv(OUT / "arboles_oos.csv", index=False, float_format="%.4f")
    frec.to_csv(OUT / "rasgos_elegidos.csv")
    res = {"puntuacion": S.mean().to_dict(), "puntuacion_p_mejora": float((S.R_test_tercio_alto > S.R_test_todos).mean()),
           "arboles": A.mean().to_dict(), "arboles_p_mejora": float((A.R_test_tercio_alto > A.R_test_todos).mean()),
           "frecuencia_rasgos": frec.round(3).to_dict()}
    (OUT / "resumen.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float))
    print(json.dumps(res, ensure_ascii=False, indent=1, default=float))
