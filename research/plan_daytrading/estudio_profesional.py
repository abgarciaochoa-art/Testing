"""Ejecuta el estudio profesional del hueco y guarda tablas y un JSON para el informe.

Uso: python research/plan_daytrading/estudio_profesional.py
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
import validacion as V  # noqa: E402

OUT = AQUI / "resultados" / "profesional"
OUT.mkdir(parents=True, exist_ok=True)


def cartera(H: pd.DataFrame, cal: pd.Index, max_dia: int = 5, riesgo: float = 0.0025) -> dict:
    g = H[(H.noticia != "resultados") & (H.hueco.abs() > 1)].copy()
    g["abs"] = g.hueco.abs()
    g = g.sort_values(["fecha", "abs"], ascending=[True, False]).groupby("fecha").head(max_dia)
    dia = g.groupby("fecha").R.sum().reindex(cal).fillna(0)
    cum = dia.cumsum()
    anio = dia.groupby(dia.index.year).sum()
    # IC del Sharpe anual por bootstrap de semanas
    sem = dia.index.strftime("%G-%V")
    b, idx = np.unique(sem, return_inverse=True)
    s1 = np.bincount(idx, dia.to_numpy(), len(b))
    s2 = np.bincount(idx, dia.to_numpy() ** 2, len(b))
    c = np.bincount(idx, minlength=len(b)).astype(float)
    dr = V.RNG.integers(0, len(b), (2000, len(b)))
    m = s1[dr].sum(1) / c[dr].sum(1)
    sd = np.sqrt(s2[dr].sum(1) / c[dr].sum(1) - m * m)
    sh = m / sd * np.sqrt(252)
    return {"ops_dia": len(g) / len(cal), "R_op": g.R.mean(), "pct_anio": 100 * riesgo * dia.mean() * 252,
            "sharpe": dia.mean() / dia.std() * np.sqrt(252), "sharpe_ic": list(np.percentile(sh, [2.5, 97.5])),
            "peor_caida_pct": 100 * riesgo * (cum - cum.cummax()).min(),
            "anios_pos": float((anio > 0).mean()), "anual_R": {int(k): float(v) for k, v in anio.round(1).items()},
            "diario": dia}


def main() -> dict:
    out = {}
    P = L.universo()
    for lado, nombre in ((-1, "corto_huecos_alza"), (1, "largo_huecos_baja")):
        H = SG.preparar(lado)
        cal = pd.Index(sorted(P.fecha.unique()))
        cal = cal[cal >= H.fecha.min()]
        regla = H[(H.noticia != "resultados")]
        r = regla.R.to_numpy()
        lo, hi = V.bootstrap_media(r, regla.semana.to_numpy())
        res = {"ops": len(r), "R": r.mean(), "ic": [lo, hi], "acierto": (r > 0).mean()}
        for desde, hasta, k in ((2007, 2018, "2007_2018"), (2019, 2026, "2019_2026"), (2023, 2026, "2023_2026")):
            g = regla[(regla.anio >= desde) & (regla.anio <= hasta)]
            a, b = V.bootstrap_media(g.R.to_numpy(), g.semana.to_numpy())
            res[f"R_{k}"] = g.R.mean()
            res[f"ic_{k}"] = [a, b]
        car = cartera(H, cal)
        dia = car.pop("diario")
        car19 = cartera(H[H.anio >= 2019], cal[cal >= "2019-01-01"])
        car19.pop("diario")
        sem = V.particiones(H, "semana", 1000)
        ani = V.particiones(H, "anio", 1000)
        wf = V.walk_forward(H)
        pl = V.placebo(H, lado, 200)
        tab, cruce = SG.todo(lado)
        tab.to_csv(OUT / f"subgrupos_{nombre}.csv", index=False, float_format="%.4f")
        cruce.to_csv(OUT / f"cruce_{nombre}.csv", index=False, float_format="%.4f")
        sem.to_csv(OUT / f"particiones_semanas_{nombre}.csv", index=False, float_format="%.4f")
        ani.to_csv(OUT / f"particiones_anios_{nombre}.csv", index=False, float_format="%.4f")
        wf.to_csv(OUT / f"walk_forward_{nombre}.csv", index=False, float_format="%.4f")
        out[nombre] = {
            "regla": res, "cartera": car, "cartera_2019": car19,
            "part_semanas": {"regla_test_media": sem.regla_test.mean(),
                             "regla_test_p5": sem.regla_test.quantile(0.05),
                             "regla_test_pos": (sem.regla_test > 0).mean(),
                             "elegida_train_sharpe": sem.elegida_train_sharpe.mean(),
                             "elegida_test_sharpe": sem.elegida_test_sharpe.mean(),
                             "regla_test_sharpe": sem.regla_test_sharpe.mean(),
                             "elegidas": sem.elegida.value_counts().head(5).to_dict(),
                             "hist": np.histogram(sem.regla_test, bins=30)[0].tolist(),
                             "hist_bordes": np.histogram(sem.regla_test, bins=30)[1].round(4).tolist()},
            "part_anios": {"regla_test_media": ani.regla_test.mean(),
                           "regla_test_p5": ani.regla_test.quantile(0.05),
                           "regla_test_pos": (ani.regla_test > 0).mean(),
                           "elegida_train_sharpe": ani.elegida_train_sharpe.mean(),
                           "elegida_test_sharpe": ani.elegida_test_sharpe.mean(),
                           "regla_test_sharpe": ani.regla_test_sharpe.mean()},
            "walk_forward": wf.round(4).to_dict("records"),
            "placebo": pl,
            "subgrupos": tab.round(4).to_dict("records"),
            "cruce": cruce.round(4).to_dict("records"),
            "curva": {k.strftime("%Y-%m"): v for k, v in dia.cumsum().resample("ME").last().round(1).items()},
        }
        print(nombre, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
    # Sharpe deflactado: pruebas = variantes de la rejilla + estrategias del laboratorio
    sharpes = []
    P2 = P.copy()
    for nombre_e, mask, d in L.estrategias(P2):
        g = P2[mask.fillna(False)]
        for f in (None, 0.25, 0.5, 1.0):
            rr = pd.Series(L.resultado_R(g, d, f), index=g.index).groupby(g.fecha).mean()
            if len(rr) > 50:
                sharpes.append(rr.mean() / rr.std())
    for lado in (-1, 1):
        H = V.tabla(lado)
        for nombre_v, (m, col) in V.variantes(H).items():
            rr = H[m].groupby("fecha")[col].mean()
            if len(rr) > 50:
                sharpes.append(rr.mean() / rr.std())
    H = SG.preparar(-1)
    cal = pd.Index(sorted(P.fecha.unique()))
    cal = cal[cal >= H.fecha.min()]
    dia = cartera(H, cal)["diario"]
    dia_activo = dia[dia != 0]
    out["dsr"] = V.sharpe_deflactado(dia_activo.to_numpy(), np.array(sharpes))
    out["dsr_2019"] = V.sharpe_deflactado(dia_activo[dia_activo.index >= "2019-01-01"].to_numpy(), np.array(sharpes))
    return out


if __name__ == "__main__":
    o = main()
    (AQUI / "resultados" / "profesional" / "resumen.json").write_text(
        json.dumps(o, ensure_ascii=False, default=lambda x: float(x) if np.isscalar(x) else str(x)))
    print(json.dumps({k: o[k] for k in ("dsr", "dsr_2019")}, default=float, indent=1))
    for n in ("corto_huecos_alza", "largo_huecos_baja"):
        print(n, {k: o[n][k] for k in ("part_semanas", "part_anios", "placebo")})
        print({k: o[n]["cartera"][k] for k in ("ops_dia", "R_op", "pct_anio", "sharpe", "sharpe_ic", "peor_caida_pct", "anios_pos")})
        print({k: o[n]["cartera_2019"][k] for k in ("ops_dia", "R_op", "pct_anio", "sharpe", "sharpe_ic", "peor_caida_pct", "anios_pos")})
