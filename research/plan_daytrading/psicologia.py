"""Lo que vive el operador: rachas, caídas y qué es normal (cartera de 5 al día, 2019-2026).

Se remuestrean días completos de 2019-2026 (bootstrap por semanas, 5.000 trayectorias) para
dar la distribución de lo que pasa en las primeras 50, 100 y 250 operaciones, y bandas de
control: si el R acumulado propio cae por debajo del percentil 5 esperado para ese número de
operaciones, algo va peor de lo que el estudio permite y hay que parar y revisar.

Uso: python research/plan_daytrading/psicologia.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import laboratorio as L  # noqa: E402
import subgrupos as SG  # noqa: E402

OUT = AQUI / "resultados" / "psicologia"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(3)


def operaciones() -> pd.DataFrame:
    H = SG.preparar(-1)
    g = H[(H.noticia != "resultados") & (H.anio >= 2019)].copy()
    return g.sort_values(["fecha", "hueco"], ascending=[True, False]).groupby("fecha").head(5)


def rachas(r: np.ndarray) -> int:
    m = c = 0
    for x in r:
        c = c + 1 if x < 0 else 0
        m = max(m, c)
    return m


if __name__ == "__main__":
    O = operaciones()
    r = O.R.to_numpy()
    out = {"ops": len(r), "R_medio": float(r.mean()), "acierto": float((r > 0).mean()),
           "stops": float((r <= -0.99).mean()), "peor_racha_real": rachas(r),
           "mayor_ganancia": float(r.max()), "p90_ganancia": float(np.percentile(r[r > 0], 90))}
    # días y semanas
    P = L.universo()
    cal = pd.Index(sorted(P.fecha.unique()))
    cal = cal[cal >= "2019-01-01"]
    dia = O.groupby("fecha").R.sum().reindex(cal).fillna(0)
    activos = dia[dia != 0]
    out["dias_con_operacion"] = float((dia != 0).mean())
    out["dias_negativos_de_los_activos"] = float((activos < 0).mean())
    sem = dia.groupby(dia.index.strftime("%G-%V")).sum()
    mes = dia.groupby(dia.index.to_period("M")).sum()
    out["semanas_negativas"] = float((sem < 0).mean())
    out["meses_negativos"] = float((mes < 0).mean())
    out["peor_semana_R"] = float(sem.min())
    out["peor_mes_R"] = float(mes.min())
    cum = dia.cumsum()
    bajo = cum < cum.cummax()
    racha_bajo = max((len(list(g)) for k, g in __import__("itertools").groupby(bajo) if k), default=0)
    out["mas_dias_seguidos_bajo_maximo"] = int(racha_bajo)
    # trayectorias de N operaciones (remuestreo de operaciones en bloques de un día)
    bloques = [g.R.to_numpy() for _, g in O.groupby("fecha")]
    res = {}
    curvas = {}
    for n in (50, 100, 250):
        fin, dd, rc = [], [], []
        for _ in range(5000):
            seq = []
            while len(seq) < n:
                seq.extend(bloques[RNG.integers(len(bloques))])
            s = np.array(seq[:n])
            c = s.cumsum()
            fin.append(c[-1])
            dd.append((c - np.maximum.accumulate(np.maximum(c, 0))).min())
            rc.append(rachas(s))
        fin, dd, rc = map(np.array, (fin, dd, rc))
        res[n] = {"R_p5": float(np.percentile(fin, 5)), "R_p25": float(np.percentile(fin, 25)),
                  "R_mediana": float(np.median(fin)), "R_p75": float(np.percentile(fin, 75)),
                  "p_negativo": float((fin < 0).mean()), "caida_mediana": float(np.median(dd)),
                  "caida_p95": float(np.percentile(dd, 5)), "racha_mediana": float(np.median(rc)),
                  "racha_p95": float(np.percentile(rc, 95))}
    # bandas de control: percentiles 5 y 50 del R acumulado tras k operaciones
    K = 300
    M = np.empty((3000, K))
    for i in range(3000):
        seq = []
        while len(seq) < K:
            seq.extend(bloques[RNG.integers(len(bloques))])
        M[i] = np.cumsum(seq[:K])
    curvas = {"k": list(range(1, K + 1)), "p5": np.percentile(M, 5, 0).round(2).tolist(),
              "p50": np.percentile(M, 50, 0).round(2).tolist(), "p95": np.percentile(M, 95, 0).round(2).tolist()}
    out["trayectorias"] = res
    out["bandas"] = curvas
    (OUT / "resumen.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "bandas"}, ensure_ascii=False, indent=1, default=float))
    print("banda p5 en 50/100/200/300:", [curvas["p5"][i - 1] for i in (50, 100, 200, 300)])
