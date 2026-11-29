"""Atributos de cada hueco para el estudio profesional:

- Noticias corporativas (SEC EDGAR, 8-K con hora de aceptación):
    resultados          8-K item 2.02 aceptado entre el cierre de ayer (16:00) y la apertura
                        de hoy (9:30), o día de resultados según el calendario de consenso
    fusiones/contratos  items 1.01, 1.02, 2.01 en esa ventana
    directivos          items 5.02, 5.03
    otra noticia        cualquier otro item no rutinario (7.01, 8.01, 2.03-2.06, 3.0x, 4.0x…)
    8-K posterior       ningún 8-K antes de abrir, pero sí uno no rutinario aceptado entre la
                        apertura de hoy y el cierre de mañana (posible noticia que se presentó
                        tarde: la SEC da hasta 4 días hábiles)
    sin 8-K             nada de lo anterior (no implica que no hubiera noticias: rebajas de
                        analistas, noticias del sector o del mercado no pasan por la SEC)
- Capitalización point-in-time: acciones en circulación presentadas a la SEC (la última
  presentada antes del día) × precio de ayer sin ajustar por splits posteriores.
- Sector y subsector GICS (clasificación actual).
- Volumen del día relativo a 20 días (se conoce al cierre, no en la apertura: solo
  descriptivo, para medir la intensidad de la noticia a posteriori).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import diario  # noqa: E402
import sec  # noqa: E402

CACHE = sec.CACHE
RUTINA = {"5.07", "5.08", "9.01"}
FUSIONES = {"1.01", "1.02", "2.01"}
DIRECTIVOS = {"5.02", "5.03"}


def ochok() -> pd.DataFrame:
    filas = []
    for f in (CACHE / "submissions").glob("*.json"):
        j = json.loads(f.read_text())
        bloque = j["filings"]["recent"] if "filings" in j else j
        cik = int(j.get("cik", f.stem.split("-")[0].replace("CIK", "")))
        d = pd.DataFrame({k: bloque[k] for k in ("form", "acceptanceDateTime", "items")})
        d = d[d.form.isin(["8-K", "8-K/A"])]
        d["cik"] = cik
        filas.append(d)
    e = pd.concat(filas, ignore_index=True).drop_duplicates()
    t = pd.to_datetime(e.acceptanceDateTime, utc=True).dt.tz_convert("America/New_York")
    e["hora"] = t.dt.tz_localize(None)
    e["items"] = e["items"].fillna("")
    return e[["cik", "form", "hora", "items"]]


def _cat(items: str) -> str:
    s = {x.strip() for x in items.split(",") if x.strip()}
    if "2.02" in s:
        return "resultados"
    if s & FUSIONES:
        return "fusiones/contratos"
    if s & DIRECTIVOS:
        return "directivos"
    if s - RUTINA:
        return "otra noticia"
    return "rutina"


def acciones_pit() -> pd.DataFrame:
    filas = []
    for f in (CACHE / "acciones").glob("*.json"):
        try:
            j = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        for u in j.get("units", {}).get("shares", []):
            filas.append((int(f.stem), pd.Timestamp(u["filed"]), pd.Timestamp(u["end"]), u["val"]))
    a = pd.DataFrame(filas, columns=["cik", "filed", "end", "acciones"])
    # varias clases o filas por presentación: suma por (cik, filed, end) y se queda la última
    a = a.groupby(["cik", "filed", "end"]).acciones.sum().reset_index()
    a = a.sort_values(["cik", "filed", "end"]).drop_duplicates(["cik", "filed"], keep="last")
    return a[["cik", "filed", "acciones"]]


def splits() -> dict[str, pd.Series]:
    out = {}
    for f in (CACHE / "splits").glob("*.json"):
        try:
            r = json.loads(f.read_text())["chart"]["result"][0]
        except Exception:  # noqa: BLE001
            continue
        ev = r.get("events", {}).get("splits", {})
        if ev:
            s = pd.Series({pd.Timestamp(v["date"], unit="s").normalize(): v["numerator"] / v["denominator"]
                           for v in ev.values()}).sort_index()
            out[f.stem] = s
    return out


def construir(umbral: float = 1.0) -> pd.DataFrame:
    import laboratorio as L

    P = L.universo()
    H = P[(P.hueco.abs() > umbral) & (P.hueco.abs() <= 15)].copy()
    emp = sec.empresas()
    H = H.merge(emp, on="valor", how="left")
    # ventanas de noticias: [ayer 16:00, hoy 9:30] y (hoy 9:30, mañana 16:00]
    cal = pd.Index(sorted(P.fecha.unique()))
    pos = cal.get_indexer(H.fecha)
    H["ayer"] = cal[np.maximum(pos - 1, 0)]
    H["manana"] = cal[np.minimum(pos + 1, len(cal) - 1)]
    E = ochok()
    E["cat"] = E["items"].map(_cat)
    orden = {"resultados": 0, "fusiones/contratos": 1, "directivos": 2, "otra noticia": 3, "rutina": 4}
    pre, post = [], []
    Eg = {c: g.sort_values("hora") for c, g in E.groupby("cik")}
    for cik, ay, hoy, man in zip(H.cik, H.ayer, H.fecha, H.manana, strict=True):
        g = Eg.get(cik) if pd.notna(cik) else None
        if g is None:
            pre.append(np.nan)
            post.append(np.nan)
            continue
        a = ay + pd.Timedelta(hours=16)
        b = hoy + pd.Timedelta(hours=9, minutes=30)
        c = man + pd.Timedelta(hours=16)
        x = g[(g.hora > a) & (g.hora <= b)]
        pre.append(min(x.cat, key=orden.get) if len(x) else "ninguno")
        y = g[(g.hora > b) & (g.hora <= c) & (g.cat != "rutina")]
        post.append(min(y.cat, key=orden.get) if len(y) else "ninguno")
    H["8k_antes"] = pre
    H["8k_despues"] = post

    def clase(r) -> str:
        if r.resultados == 1 or r["8k_antes"] == "resultados":
            return "resultados"
        if r["8k_antes"] in ("fusiones/contratos", "directivos", "otra noticia"):
            return r["8k_antes"]
        if r["8k_despues"] not in ("ninguno",) and pd.notna(r["8k_despues"]):
            return "8-K posterior"
        if pd.isna(r.cik) or r.cik < 0 or pd.isna(r["8k_antes"]):
            return "sin datos SEC"
        return "sin 8-K"
    H["noticia"] = H.apply(clase, axis=1)
    # capitalización point-in-time
    A = acciones_pit()
    S = splits()
    H = H.sort_values("fecha")
    H["cik"] = H.cik.fillna(-1).astype("int64")
    H["fecha"] = H.fecha.astype("datetime64[ns]")
    A["filed"] = A.filed.astype("datetime64[ns]")
    A["cik"] = A.cik.astype("int64")
    H = pd.merge_asof(H, A.sort_values("filed"), left_on="fecha", right_on="filed", by="cik",
                      direction="backward")
    factor = np.ones(len(H))
    for i, (v, f) in enumerate(zip(H.valor, H.fecha, strict=True)):
        s = S.get(v)
        if s is not None:
            factor[i] = s[s.index > f].prod()
    prev_bruto = (H.precio - H.hueco * H.atr) * factor  # cierre de ayer sin ajustar
    H["capitalizacion"] = prev_bruto * H.acciones
    H.loc[(H.filed < H.fecha - pd.Timedelta(days=400)), "capitalizacion"] = np.nan  # dato viejo
    # unidades mal declaradas en algunas presentaciones: fuera de 0,5.000 M$ a 6 billones
    H.loc[(H.capitalizacion < 5e8) | (H.capitalizacion > 6e12), "capitalizacion"] = np.nan
    return H.drop(columns=["filed"])


def cargar() -> pd.DataFrame:
    f = diario.CACHE / "huecos_atributos.parquet"
    if not f.exists():
        construir().to_parquet(f)
    return pd.read_parquet(f)


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    H = cargar()
    print(H.shape)
    print(H.groupby(np.sign(H.hueco)).noticia.value_counts(normalize=True).round(3).unstack(0).to_string())
    print("con capitalización:", H.capitalizacion.notna().mean().round(3))
    print(H.capitalizacion.describe().round(0))
    print(H.sector.value_counts(dropna=False).head(12))
