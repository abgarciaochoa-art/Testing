"""Plantilla de órdenes para Interactive Brokers (TWS o IB Gateway) con ib_insync.

SIN PROBAR CONTRA IBKR (no hay cuenta en el entorno donde se escribió). Úsala solo en la
cuenta de PAPEL (puerto 7497) hasta comprobar cada paso. Revisa que tu cuenta permite cortos
en acciones de EE. UU. y que tienes los permisos de mercado.

Flujo para cada valor elegido por el escáner (archivo escaner_AAAA-MM-DD.csv):
  1. Antes de las 9:28 de Nueva York (15:28 en España): venta en corto LIMITADA A LA APERTURA
     (orderType LMT, tif OPG) con límite = cierre de ayer + 1 ATR. Solo se ejecuta en la subasta
     si la apertura llega a ese precio, que es justo la regla (hueco ≥ 1 ATR).
  2. Si se ejecuta: stop de compra a precio de ejecución + 0,5 ATR.
  3. Salida a la hora elegida (10:00 o 15:55): cancela el stop y recompra a mercado.
     Se evita la orden MOC para no tener stop y MOC vivos a la vez después de las 15:50.

Uso:
  pip install ib_insync pandas
  python ordenes_ibkr.py escaner_2026-12-01.csv --salida 10:00 --max 5 --puerto 7497
"""

from __future__ import annotations

import argparse
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
from ib_insync import IB, LimitOrder, MarketOrder, Stock, StopOrder

NY = ZoneInfo("America/New_York")


def hora_ny() -> datetime:
    return datetime.now(NY)


def esperar_hasta(ib: IB, hh: int, mm: int) -> None:
    while (h := hora_ny()).hour * 60 + h.minute < hh * 60 + mm:
        ib.sleep(5)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("escaner")
    ap.add_argument("--salida", default="10:00", help="10:00 o 15:55 (hora de Nueva York)")
    ap.add_argument("--max", type=int, default=5)
    ap.add_argument("--puerto", type=int, default=7497, help="7497 = papel, 7496 = real")
    a = ap.parse_args()
    E = pd.read_csv(a.escaner)
    E = E[E.operar].head(a.max)
    if E.empty:
        print("Nada que operar hoy.")
        return
    ib = IB()
    ib.connect("127.0.0.1", a.puerto, clientId=7)
    vivas = {}
    for r in E.itertuples():
        c = Stock(r.valor.replace("-", " "), "SMART", "USD")
        ib.qualifyContracts(c)
        o = LimitOrder("SELL", int(r.acciones), float(r.limite_apertura), tif="OPG")
        vivas[r.valor] = (c, ib.placeOrder(c, o), float(r.stop_dist))
        print(f"{r.valor}: corto LOO {r.acciones} acciones, límite {r.limite_apertura}")
    # tras la apertura: poner los stops de las que se ejecutaron
    esperar_hasta(ib, 9, 31)
    ib.sleep(20)
    stops = {}
    for v, (c, t, dist) in vivas.items():
        if t.orderStatus.status == "Filled":
            px = t.orderStatus.avgFillPrice
            s = StopOrder("BUY", int(t.order.totalQuantity), round(px + dist, 2), tif="DAY")
            stops[v] = (c, ib.placeOrder(c, s), int(t.order.totalQuantity))
            print(f"{v}: ejecutada a {px:.2f}; stop de compra en {px + dist:.2f}")
        else:
            print(f"{v}: no se ejecutó (la apertura no llegó al límite)")
    # salida a la hora elegida
    hh, mm = (int(x) for x in a.salida.split(":"))
    esperar_hasta(ib, hh, mm)
    for v, (c, s, q) in stops.items():
        if s.orderStatus.status != "Filled":
            ib.cancelOrder(s.order)
            ib.sleep(1)
            ib.placeOrder(c, MarketOrder("BUY", q))
            print(f"{v}: cerrada a mercado a las {a.salida}")
        else:
            print(f"{v}: ya cerrada por el stop")
    ib.sleep(10)
    ib.disconnect()


if __name__ == "__main__":
    main()
