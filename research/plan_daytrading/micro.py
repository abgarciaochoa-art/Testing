"""Microestructura de la apertura en los huecos al alza (velas de 5 minutos con pre y post
mercado, septiembre-noviembre 2026, todo el S&P 500). Muestra pequeña (~60 sesiones): sirve
para la implementación y para orientar, no como prueba.

1. Implementación: ¿el hueco indicado a las 9:25 (último precio de premercado) predice el de
   la apertura oficial? Aciertos, falsos positivos y señales perdidas.
2. Formación del hueco: cuánto se hizo tras el cierre de ayer (16:00-20:00) y cuánto en el
   premercado (4:00-9:30); tendencia de la última media hora antes de abrir; apertura frente
   al máximo del premercado.
3. Primeros minutos: volumen de la primera vela de 5 minutos frente a lo normal y su color;
   entrar a las 9:35 según el color.
4. Camino medio después de abrir, momento en que salta el stop y salida a distintas horas.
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

CACHE = eventos.diario.CACHE
OUT = AQUI / "resultados" / "micro"
OUT.mkdir(parents=True, exist_ok=True)
NY = "America/New_York"
COSTE, DESLIZ = 1e-4, 1e-4


def leer(tk: str) -> pd.DataFrame | None:
    f = CACHE / "m5pp" / f"{tk}.json"
    if not f.exists():
        return None
    try:
        r = json.loads(f.read_text())["chart"]["result"][0]
    except Exception:  # noqa: BLE001
        return None
    q = r["indicators"]["quote"][0]
    d = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")},
                     index=pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(NY).tz_localize(None))
    return d.dropna(subset=["open", "close"])


def casos() -> pd.DataFrame:
    H = eventos.cargar()
    H = H[(H.hueco > 0.5) & (H.fecha >= "2026-09-01")]  # > 0,5 para estudiar también el umbral
    filas = []
    for tk, g in H.groupby("valor"):
        d = leer(tk)
        if d is None:
            continue
        dias = sorted(set(d.index.normalize()))
        reg = d.between_time("09:30", "15:55")
        primera = reg.groupby(reg.index.normalize()).volume.first()
        base_vol = primera.rolling(10, min_periods=5).mean().shift()
        for r in g.itertuples():
            f = r.fecha
            if f not in dias:
                continue
            i = dias.index(f)
            if i == 0:
                continue
            ayer = dias[i - 1]
            post = d[(d.index >= ayer + pd.Timedelta(hours=16)) & (d.index < ayer + pd.Timedelta(hours=20))]
            pre = d[(d.index >= f + pd.Timedelta(hours=4)) & (d.index < f + pd.Timedelta(hours=9, minutes=30))]
            ses = d[(d.index >= f + pd.Timedelta(hours=9, minutes=30)) & (d.index < f + pd.Timedelta(hours=16))]
            if len(ses) < 60 or len(pre) < 6:
                continue
            prev, atr = r.precio - r.hueco * r.atr, r.atr
            p925 = pre.close.iloc[-1]
            p900 = pre[pre.index <= f + pd.Timedelta(hours=9)].close
            p900 = p900.iloc[-1] if len(p900) else np.nan
            p_post = post.close.iloc[-1] if len(post) else prev
            o = ses.open.iloc[0]
            camino = (o - ses.close.to_numpy()) / atr          # a favor del corto, en ATR
            sube = (ses.high.cummax().to_numpy() - o) / atr     # máximo adverso acumulado
            filas.append({
                "valor": tk, "fecha": f, "noticia": r.noticia, "hueco": r.hueco, "atr": atr, "prev": prev,
                "hueco_925": (p925 - prev) / atr, "hueco_post": (p_post - prev) / atr,
                "premercado": (p925 - p_post) / atr, "tend_pre": (p925 - p900) / atr,
                "ap_vs_max_pre": (o - pre.high.max()) / atr,
                "vol1": ses.volume.iloc[0] / base_vol.get(f, np.nan) if base_vol.get(f, np.nan) > 0 else np.nan,
                "vela1": np.sign(ses.close.iloc[0] - ses.open.iloc[0]),
                "camino": camino.tolist(), "sube": sube.tolist(),
                "o": o, "c1": ses.close.iloc[0], "h_desde1": ses.high.iloc[1:].cummax().tolist(),
                "cierres": ses.close.tolist(),
            })
    return pd.DataFrame(filas)


def R_corto(c: pd.DataFrame, f: float = 0.5, salida: int = -1, entrada: str = "apertura") -> np.ndarray:
    """R de cada caso: corto, stop f·ATR, salida en la vela ``salida`` (−1: cierre)."""
    out = []
    for r in c.itertuples():
        if entrada == "apertura":
            e = r.o
            altos = np.array(r.sube) * r.atr + r.o
            cierres = np.array(r.cierres)
        else:  # 9:35, al cierre de la primera vela
            e = r.c1
            altos = np.array(r.h_desde1)
            cierres = np.array(r.cierres[1:])
        stop = e + f * r.atr
        k = len(cierres) - 1 if salida == -1 else min(salida, len(cierres) - 1)
        tocado = np.where(altos[: k + 1] >= stop)[0]
        if len(tocado):
            res = -1.0
            cst = (2 * COSTE + DESLIZ) * e / (f * r.atr)
        else:
            res = (e - cierres[k]) / (f * r.atr)
            cst = 2 * COSTE * e / (f * r.atr)
        out.append(res - cst)
    return np.array(out)


def resumen(r: np.ndarray, fechas: pd.Series) -> dict:
    s = pd.Series(r, index=fechas.index)
    pd_ = s.groupby(fechas).mean()
    return {"ops": len(r), "R": float(r.mean()), "acierto": float((r > 0).mean()),
            "t": float(pd_.mean() / pd_.std() * np.sqrt(len(pd_))) if len(pd_) > 2 else np.nan}


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    C = casos()
    C.to_pickle(CACHE / "micro_casos.pkl")
    out = {}
    # 1. implementación: ¿el hueco de las 9:25 anticipa el de la apertura?
    s_real = C.hueco > 1
    s_pre = C.hueco_925 > 1
    out["implementacion"] = {
        "casos": int(len(C)), "correlacion": float(np.corrcoef(C.hueco, C.hueco_925)[0, 1]),
        "senales_reales": int(s_real.sum()), "detectadas_925": int((s_real & s_pre).sum()),
        "falsas_925": int((~s_real & s_pre).sum()),
        "dif_mediana_ATR": float((C.hueco - C.hueco_925).median()),
        "dif_p90_ATR": float((C.hueco - C.hueco_925).abs().quantile(0.9))}
    # base: huecos > 1 ATR sin resultados
    B = C[(C.hueco > 1) & (C.noticia != "resultados")].copy()
    B["R"] = R_corto(B)
    out["base"] = resumen(B.R.to_numpy(), B.fecha)
    print("implementación:", out["implementacion"]); print("base:", out["base"])
    grupos = {}
    B["form"] = np.where(B.hueco_post / B.hueco >= 0.6, "tras el cierre de ayer", np.where(B.hueco_post / B.hueco <= 0.25, "en el premercado", "mixto"))
    for k, g in B.groupby("form"):
        grupos[f"formación: {k}"] = resumen(g.R.to_numpy(), g.fecha)
    for k, g in B.groupby(np.where(B.tend_pre > 0.1, "sube en la última media hora", np.where(B.tend_pre < -0.1, "baja en la última media hora", "plano"))):
        grupos[f"premercado: {k}"] = resumen(g.R.to_numpy(), g.fecha)
    for k, g in B.groupby(np.where(B.ap_vs_max_pre >= -0.05, "abre en el máximo del premercado", "abre por debajo del máximo")):
        grupos[f"apertura: {k}"] = resumen(g.R.to_numpy(), g.fecha)
    q = pd.qcut(B.vol1, 3, labels=["bajo", "medio", "alto"])
    for k, g in B.groupby(q, observed=True):
        grupos[f"volumen de la 1.ª vela: {k}"] = resumen(g.R.to_numpy(), g.fecha)
    out["grupos"] = grupos
    print(pd.DataFrame(grupos).T.round(3).to_string())
    # 3. entrar a las 9:35 según el color de la primera vela
    B["R935"] = R_corto(B, entrada="935")
    e935 = {}
    for k, g in B.groupby("vela1"):
        e935[{1.0: "1.ª vela verde", -1.0: "1.ª vela roja", 0.0: "1.ª vela plana"}[k]] = {
            "entrada 9:30": resumen(g.R.to_numpy(), g.fecha), "entrada 9:35": resumen(g.R935.to_numpy(), g.fecha)}
    out["vela1"] = e935
    print(json.dumps(e935, indent=1, ensure_ascii=False, default=float))
    # 4. camino medio, momento del stop y salidas
    cam = np.array([x[:78] for x in B.camino if len(x) >= 78])
    out["camino_medio"] = cam.mean(0).round(4).tolist()
    sube = [np.array(x) for x in B.sube]
    momento = [int(np.argmax(x >= 0.5)) for x in sube if (x >= 0.5).any()]
    out["stop_tocado"] = float(np.mean([(x >= 0.5).any() for x in sube]))
    out["stop_minuto"] = np.percentile(np.array(momento) * 5 + 5, [25, 50, 75]).tolist()
    out["stop_antes_10"] = float(np.mean(np.array(momento) * 5 + 5 <= 30))
    sal = {}
    for nombre, k in (("10:00", 5), ("10:30", 11), ("11:30", 23), ("13:00", 41), ("14:30", 59), ("cierre", -1)):
        sal[nombre] = resumen(R_corto(B, salida=k), B.fecha)
    out["salidas"] = sal
    print("stop tocado", out["stop_tocado"], "minutos (p25, p50, p75)", out["stop_minuto"], "antes de las 10:00", out["stop_antes_10"])
    print(pd.DataFrame(sal).T.round(3).to_string())
    (OUT / "resumen.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float))
