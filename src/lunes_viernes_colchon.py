import math
from datetime import date, timedelta
import polars as pl

def obtener_jueves_trimestrales(anio_ini: int = 2010, anio_fin: int = 2027):
    jueves_cierre = set()
    for anio in range(anio_ini, anio_fin + 1):
        for mes in (3, 6, 9, 12):
            p_dia = date(anio, mes, 1)
            tercer_viernes = p_dia + timedelta(days=((4 - p_dia.weekday()) % 7) + 14)
            jueves_cierre.add(tercer_viernes - timedelta(days=1))
    return jueves_cierre

def simular_lunes_viernes_colchon_ui(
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
    ]).sort("ny_dt")

    df_1h = df.group_by_dynamic("ny_dt", every="1h").agg([
        pl.col("open").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").last().alias("close"),
        pl.col("dia_op").first().alias("dia_op"),
        pl.col("dia_sem").first().alias("dia_sem"),
        pl.col("semana_op").first().alias("semana_op"),
    ]).with_columns(
        (pl.col("high") - pl.col("low")).rolling_mean(window_size=24).alias("atr24")
    ).drop_nulls().sort("ny_dt")

    jueves_trim = obtener_jueves_trimestrales(anio_inicio, 2027)
    costo_spread_pts = slippage_ticks * tick
    valor_tick_usd = max(tick * valor_punto_usd, 1e-6)
    # Ticks exactos necesarios para cubrir spread + comisión RT + 1 tick limpio de ganancia neta
    ticks_be_positivo = slippage_ticks + math.ceil(comision_rt_usd / valor_tick_usd) + 1
    trades = []

    def registrar_trade(fecha_str: str, tipo_str: str, pts_brutos: float, atr_ref: float):
        pts_netos = pts_brutos - costo_spread_pts
        usd_neto = round(float((pts_netos * valor_punto_usd) - comision_rt_usd), 2)
        r_neto = round(float(pts_netos / atr_ref), 2)
        trades.append({
            "fecha": fecha_str,
            "tipo": tipo_str,
            "res": "TP" if usd_neto > 0 else "SL",
            "r": r_neto,
            "puntos_netos": round(float(pts_netos), 2),
            "pnl_real_usd": usd_neto,
        })

    for _, sub in df_1h.group_by("semana_op", maintain_order=True):
        if len(sub) < 40:
            continue

        o, h, l, c = sub["open"].to_numpy(), sub["high"].to_numpy(), sub["low"].to_numpy(), sub["close"].to_numpy()
        atr24, d_sem = sub["atr24"].to_numpy(), sub["dia_sem"].to_numpy()
        dias, dts = sub["dia_op"].to_list(), sub["ny_dt"].to_list()

        if d_sem[0] != 1 or d_sem[-1] != 5:
            continue

        idx_lunes = [idx for idx, d in enumerate(d_sem) if d == 1]
        if not idx_lunes or idx_lunes[-1] >= len(sub) - 1:
            continue

        ent = o[0]
        dt_ent = dts[0].strftime("%Y-%m-%d %H:%M")
        min_l = min(l[idx] for idx in idx_lunes)
        cierre_l = c[idx_lunes[-1]]
        atr_l = max(atr24[idx_lunes[-1]], tick)

        if (cierre_l - min_l) / atr_l < umbral_colchon_atr:
            registrar_trade(dt_ent, "LUN_VIE_SALIDA_LUNES", cierre_l - ent, atr_l)
            continue

        sl_actual = min_l - tick
        be_activado = False
        salio = False

        for i in range(idx_lunes[-1] + 1, len(sub)):
            if l[i] <= sl_actual:
                etq = "LUN_VIE_BREAKEVEN_PROFIT" if be_activado else "LUN_VIE_SL_MIN_LUNES"
                registrar_trade(dt_ent, etq, sl_actual - ent, atr_l)
                salio = True
                break

            # Activar Breakeven positivo (+1 tick neto sobre comisiones y spread) al alcanzar +1.5 ATR
            if not be_activado and (h[i] - ent) >= (1.5 * atr_l):
                sl_actual = ent + (ticks_be_positivo * tick)
                be_activado = True

            if dias[i] in jueves_trim and dts[i].hour >= 16:
                registrar_trade(dt_ent, "LUN_VIE_CIERRE_TRIM", c[i] - ent, atr_l)
                salio = True
                break

        if not salio:
            registrar_trade(dt_ent, "LUN_VIE_CIERRE_VIERNES", c[-1] - ent, atr_l)

    return trades
