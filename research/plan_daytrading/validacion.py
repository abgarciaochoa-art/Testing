"""Validación de la estrategia del hueco (vender huecos al alza; secundariamente, comprar
huecos a la baja) con métodos que no dependen de una sola división de la muestra.

1. Particiones aleatorias por semanas (1.000): cada semana va a entrenamiento o a prueba al
   azar (50/50). Para la regla fija se mide su resultado en prueba; además, en cada partición
   se elige la mejor variante en entrenamiento (umbral de hueco × stop × filtro de noticias,
   por Sharpe por operación) y se mide en prueba: la diferencia entre lo que promete en
   entrenamiento y lo que da en prueba es el sobreajuste.
2. Lo mismo con particiones aleatorias por años (1.000 de las 184.756 posibles 10/10).
3. Walk-forward: cada año se elige la variante con los años anteriores y se opera ese año.
4. Intervalos de confianza por bootstrap de bloques semanales (las operaciones de una
   semana se remuestrean juntas para respetar la correlación).
5. Placebo: las mismas fechas y la misma regla, pero en acciones sin hueco (|hueco| < 0,25),
   y las mismas acciones en otros días sin hueco. Si el resultado viniera de una deriva
   general del mercado o de esas acciones, el placebo también ganaría.
6. Sharpe deflactado (Bailey y López de Prado, 2014) por el número de pruebas hechas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import eventos  # noqa: E402
import laboratorio as L  # noqa: E402

OUT = AQUI / "resultados"
RNG = np.random.default_rng(20261129)
STOPS = (0.25, 0.5, 0.75, 1.0)
UMBRALES = (1.0, 1.25, 1.5, 2.0)
FILTROS = {"sin resultados": lambda h: h.noticia != "resultados",
           "sin resultados ni fusiones": lambda h: ~h.noticia.isin(["resultados", "fusiones/contratos"]),
           "todas": lambda h: pd.Series(True, index=h.index)}


def tabla(lado: int = -1) -> pd.DataFrame:
    """Una fila por hueco con el R de cada stop (corto en huecos al alza si lado = −1)."""
    H = eventos.cargar()
    H = H[np.sign(H.hueco) == -lado].copy()
    for f in STOPS:
        H[f"R_{f}"] = L.resultado_R(H, lado, f)
    H["semana"] = H.fecha.dt.strftime("%G-%V")
    H["anio"] = H.fecha.dt.year
    return H


def variantes(H: pd.DataFrame) -> dict[str, tuple[np.ndarray, str]]:
    """(máscara, columna de R) de cada variante de la rejilla."""
    out = {}
    for fn, f in FILTROS.items():
        m0 = f(H).to_numpy()
        for u in UMBRALES:
            for s in STOPS:
                out[f"{fn} · hueco>{u} · stop {s}"] = (m0 & (H.hueco.abs() > u).to_numpy(), f"R_{s}")
    return out


REGLA = "sin resultados · hueco>1.0 · stop 0.5"


def _agregados(H: pd.DataFrame, clave: str) -> tuple[np.ndarray, dict]:
    """Por bloque (semana o año) y variante: suma, suma de cuadrados y número de operaciones."""
    bloques, idx = np.unique(H[clave].to_numpy(), return_inverse=True)
    A = {}
    for nombre, (m, col) in variantes(H).items():
        r = np.where(m, H[col].to_numpy(), 0.0)
        A[nombre] = (np.bincount(idx, r, len(bloques)), np.bincount(idx, r * r, len(bloques)),
                     np.bincount(idx, m.astype(float), len(bloques)))
    return bloques, A


def particiones(H: pd.DataFrame, clave: str, n: int = 1000) -> pd.DataFrame:
    bloques, A = _agregados(H, clave)
    nombres = list(A)
    S = np.array([A[k][0] for k in nombres])
    Q = np.array([A[k][1] for k in nombres])
    N = np.array([A[k][2] for k in nombres])
    k_regla = nombres.index(REGLA)
    filas = []
    for _ in range(n):
        tr = RNG.random(len(bloques)) < 0.5
        te = ~tr
        def met(mask):
            s, q, c = S[:, mask].sum(1), Q[:, mask].sum(1), N[:, mask].sum(1)
            m = s / np.maximum(c, 1)
            sd = np.sqrt(np.maximum(q / np.maximum(c, 1) - m * m, 1e-12))
            return m, m / sd, c
        m_tr, sh_tr, c_tr = met(tr)
        m_te, sh_te, c_te = met(te)
        sh_tr = np.where(c_tr >= 200, sh_tr, -np.inf)
        k = int(np.argmax(sh_tr))
        filas.append({"regla_train": m_tr[k_regla], "regla_test": m_te[k_regla],
                      "elegida": nombres[k], "elegida_train_sharpe": sh_tr[k],
                      "elegida_test_sharpe": sh_te[k], "regla_test_sharpe": sh_te[k_regla],
                      "elegida_test_R": m_te[k], "ops_test": c_te[k_regla]})
    return pd.DataFrame(filas)


def walk_forward(H: pd.DataFrame, desde: int = 2010) -> pd.DataFrame:
    V = variantes(H)
    filas = []
    for y in range(desde, int(H.anio.max()) + 1):
        pas = (H.anio < y).to_numpy()
        hoy = (H.anio == y).to_numpy()
        mejor, mejor_sh = None, -np.inf
        for nombre, (m, col) in V.items():
            r = H[col].to_numpy()[m & pas]
            if len(r) >= 200 and r.mean() / r.std() > mejor_sh:
                mejor, mejor_sh = nombre, r.mean() / r.std()
        m, col = V[mejor]
        r = H[col].to_numpy()[m & hoy]
        mr, colr = V[REGLA]
        rr = H[colr].to_numpy()[mr & hoy]
        filas.append({"anio": y, "elegida": mejor, "R_elegida": r.mean(), "ops": len(r),
                      "R_regla": rr.mean(), "ops_regla": len(rr)})
    return pd.DataFrame(filas)


def bootstrap_media(r: np.ndarray, bloque: np.ndarray, n: int = 2000) -> tuple[float, float]:
    """IC 95 % de la media remuestreando bloques (semanas) completos."""
    b, idx = np.unique(bloque, return_inverse=True)
    s = np.bincount(idx, r, len(b))
    c = np.bincount(idx, minlength=len(b)).astype(float)
    draws = RNG.integers(0, len(b), (n, len(b)))
    medias = s[draws].sum(1) / c[draws].sum(1)
    return tuple(np.percentile(medias, [2.5, 97.5]))


def placebo(H: pd.DataFrame, lado: int = -1, n: int = 200) -> dict:
    """Misma regla en acciones sin hueco: mismas fechas (otras acciones) y mismas acciones
    (otros días)."""
    P = L.universo()
    tranq = P[P.hueco.abs() < 0.25]
    regla = H[(H.noticia != "resultados") & (H.hueco.abs() > 1)]
    real = L.resultado_R(regla, lado, 0.5).mean()
    # mismas fechas, otras acciones: tantas como operaciones haya ese día
    cuenta = regla.groupby("fecha").size()
    por_fecha = {f: g.index.to_numpy() for f, g in tranq[tranq.fecha.isin(cuenta.index)].groupby("fecha")}
    r_t = L.resultado_R(tranq, lado, 0.5)
    serie_t = pd.Series(r_t, index=tranq.index)
    medias_f = []
    for _ in range(n):
        idx = np.concatenate([RNG.choice(por_fecha[f], min(k, len(por_fecha[f])), replace=False)
                              for f, k in cuenta.items() if f in por_fecha])
        medias_f.append(serie_t.loc[idx].mean())
    # mismas acciones, otros días sin hueco
    por_valor = {v: g.index.to_numpy() for v, g in tranq.groupby("valor")}
    cv = regla.groupby("valor").size()
    medias_v = []
    for _ in range(n):
        idx = np.concatenate([RNG.choice(por_valor[v], k, replace=True) for v, k in cv.items() if v in por_valor])
        medias_v.append(serie_t.loc[idx].mean())
    return {"real": real, "placebo_fechas_media": np.mean(medias_f),
            "placebo_fechas_p99": np.percentile(medias_f, 99),
            "placebo_valores_media": np.mean(medias_v),
            "placebo_valores_p99": np.percentile(medias_v, 99)}


def sharpe_deflactado(diario_R: np.ndarray, sharpes_pruebas: np.ndarray, nula: bool = True) -> dict:
    """DSR de Bailey y López de Prado (2014) con Sharpe diario no anualizado.

    ``nula=True``: la varianza de los Sharpe entre pruebas es la de su error de muestreo si
    ninguna tuviera ventaja (≈ 1/T). Es la versión adecuada aquí porque la rejilla incluye
    estrategias espejo (largo y corto de la misma señal) cuya dispersión no es ruido de
    búsqueda. ``nula=False`` usa la varianza observada entre pruebas (mucho más exigente)."""
    sr = diario_R.mean() / diario_R.std(ddof=1)
    T = len(diario_R)
    g3 = stats.skew(diario_R)
    g4 = stats.kurtosis(diario_R, fisher=False)
    N = len(sharpes_pruebas)
    v = 1.0 / T if nula else np.var(sharpes_pruebas, ddof=1)
    em = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr * sr)
    return {"sharpe_diario": sr, "sharpe_anual": sr * np.sqrt(252), "pruebas": N,
            "sharpe_umbral_diario": sr0, "dsr": stats.norm.cdf(z)}
