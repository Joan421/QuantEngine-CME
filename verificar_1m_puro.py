import os
import math
import polars as pl
from src.lunes_viernes_colchon import (
    obtener_jueves_trimestrales,
    simular_lunes_viernes_colchon_ui,
)

def ruta_datos(simbolo: str) -> str:
    ruta_local = rf"C:\Datos_Futuros\{simbolo}_1m.parquet"
    return ruta_local if os.path.exists(ruta_local) else rf"data/{simbolo}_sample.parquet"

def simular_1m_puro_pesimista(
    ruta_parquet: str,
    tick: float,
    anio_inicio: int = 2020,
    umbral_colchon_atr: float = 1.50,
    valor_punto_usd: float = 0.20,
    comision_rt_usd: float = 0.44,
    slippage_ticks: int = 2,
):
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")

    df = df.with_columns(
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.date().alias("dia_op")
    ).filter((pl.col("dia_op").dt.weekday() <= 5) & (pl.col("dia_op").dt.year() >= anio_inicio)).with_columns([
        pl.col("dia_op").dt.weekday().alias("dia_sem"),
        (pl.col("dia_op").dt.iso_year().cast(pl.Utf8) + "_" + pl.col("dia_op").dt.week().cast(pl.Utf8)).alias("semana_op"),
        pl.col("ny_dt").dt.hour().alias("hora_ny"),
    ]).sort("ny_dt")

    # ATR de 24h calculado por ventana móvil de 1,440 minutos (24h * 60m) desplazado 1 minuto
    df_atr = (
        df.group_by_dynamic("ny_dt", every="1h")
        .agg([pl.col("high").max().alias("h_1h"), pl.col("low").min().alias("l_1h")])
        .with_columns((pl.col("h_1h") - pl.col("l_1h")).rolling_mean(window_size=24).shift(1).alias("atr24"))
        .select(["ny_dt", "atr24"])
    )
    df_1m = df.join_asof(df_atr, on="ny_dt", strategy="backward").drop_nulls(subset=["atr24"]).sort("ny_dt")

    jueves_trim = obtener_jueves_trimestrales(anio_inicio, 2027)
    costo_spread_pts = slippage_ticks * tick
    valor_tick_usd = max(tick * valor_punto_usd, 1e-6)
    ticks_be_positivo = slippage_ticks + math.ceil(comision_rt_usd / valor_tick_usd) + 1
    trades = []

    def registrar(fecha_str: str, tipo_str: str, pts_brutos: float):
        pts_netos = pts_brutos - costo_spread_pts
        usd_neto = round(float((pts_netos * valor_punto_usd) - comision_rt_usd), 2)
        trades.append({"tipo": tipo_str, "res": "TP" if usd_neto > 0 else "SL", "pnl_real_usd": usd_neto})

    for _, sub in df_1m.group_by("semana_op", maintain_order=True):
        if len(sub) < 1500:
            continue

        o, h, l, c = sub["open"].to_numpy(), sub["high"].to_numpy(), sub["low"].to_numpy(), sub["close"].to_numpy()
        atr24, d_sem, horas = sub["atr24"].to_numpy(), sub["dia_sem"].to_numpy(), sub["hora_ny"].to_numpy()
        dias, dts = sub["dia_op"].to_list(), sub["ny_dt"].to_list()

        if d_sem[0] != 1 or d_sem[-1] != 5:
            continue

        idx_fin_lunes = -1
        for k in range(len(d_sem) - 1):
            if d_sem[k] == 1 and d_sem[k + 1] > 1:
                idx_fin_lunes = k
                break
        if idx_fin_lunes < 60 or idx_fin_lunes >= len(sub) - 1:
            continue

        ent = float(o[0])
        dt_ent = dts[0].strftime("%Y-%m-%d %H:%M")
        min_l = float(l[: idx_fin_lunes + 1].min())
        cierre_l = float(c[idx_fin_lunes])
        atr_l = max(float(atr24[idx_fin_lunes]), tick)

        if (cierre_l - min_l) / atr_l < umbral_colchon_atr:
            registrar(dt_ent, "SALIDA_LUNES", cierre_l - ent)
            continue

        sl_actual = min_l - tick
        be_activado = False
        salio = False
        nivel_activacion_be = ent + (1.5 * atr_l)
        nivel_sl_be = ent + (ticks_be_positivo * tick)

        for i in range(idx_fin_lunes + 1, len(sub)):
            # 1. ¿Este minuto tocó el SL actual?
            if l[i] <= sl_actual:
                registrar(dt_ent, "BREAKEVEN" if be_activado else "SL_MIN_LUNES", sl_actual - ent)
                salio = True
                break

            # 2. ¿Este minuto activó Breakeven?
            if not be_activado and h[i] >= nivel_activacion_be:
                sl_actual = nivel_sl_be
                be_activado = True
                # Regla pesimista intraminuto: si en este MISMO minuto el cierre cayó bajo el nuevo SL de BE, nos saca en BE
                if c[i] <= sl_actual:
                    registrar(dt_ent, "BREAKEVEN_MISMO_MIN", sl_actual - ent)
                    salio = True
                    break

            if dias[i] in jueves_trim and horas[i] >= 16:
                registrar(dt_ent, "CIERRE_TRIM", float(c[i]) - ent)
                salio = True
                break

        if not salio:
            registrar(dt_ent, "CIERRE_VIERNES", float(c[-1]) - ent)

    return trades

if __name__ == "__main__":
    for sym, nom, tk, vp in [("NQ", "NNQ", 0.25, 0.20), ("ES", "NES", 0.25, 0.50), ("YM", "NDOW", 1.0, 0.05)]:
        t_actual = simular_lunes_viernes_colchon_ui(ruta_datos(sym), tk, 2020, 1.50, vp, 0.44, 2)
        t_pesimista = simular_1m_puro_pesimista(ruta_datos(sym), tk, 2020, 1.50, vp, 0.44, 2)

        neto_act = sum(x["pnl_real_usd"] for x in t_actual)
        wr_act = sum(1 for x in t_actual if x["res"] == "TP") / len(t_actual) * 100

        neto_pes = sum(x["pnl_real_usd"] for x in t_pesimista)
        wr_pes = sum(1 for x in t_pesimista if x["res"] == "TP") / len(t_pesimista) * 100

        print(f"{nom:<5} | Motor Actual (1m): {wr_act:.2f}% WR | ${neto_act:+8.2f}  <--->  1m Pesimista Estricto: {wr_pes:.2f}% WR | ${neto_pes:+8.2f}")
