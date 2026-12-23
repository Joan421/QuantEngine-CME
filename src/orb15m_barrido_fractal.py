# ================= SECCIÓN 1: PREPARACIÓN DE DATOS Y FRACTALIDAD TRIMESTRAL =================
import math
from datetime import date, timedelta
import numpy as np
import polars as pl

def obtener_dias_noticias_macro(anio_ini: int = 2010, anio_fin: int = 2027):
    dias_bloqueados = set()
    for anio in range(anio_ini, anio_fin + 1):
        for mes in range(1, 13):
            p_dia = date(anio, mes, 1)
            primer_viernes = p_dia + timedelta(days=((4 - p_dia.weekday()) % 7))
            dias_bloqueados.add(primer_viernes)
            for d in range(10, 15):
                try:
                    dt_cpi = date(anio, mes, d)
                    if dt_cpi.weekday() in (1, 2, 3):
                        dias_bloqueados.add(dt_cpi)
                except ValueError:
                    pass
            if mes in (1, 3, 5, 6, 7, 9, 11, 12):
                tercer_mie = p_dia + timedelta(days=((2 - p_dia.weekday()) % 7) + 14)
                dias_bloqueados.add(tercer_mie)
    return dias_bloqueados

def simular_orb15m_barrido_ui(
    ruta_parquet: str,
    tick: float,
    anio_inicio: int = 2020,
    valor_punto_usd: float = 0.20,
    comision_rt_usd: float = 0.44,
    slippage_ticks: int = 2,
    filtrar_noticias: bool = True,
):
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")

    df = df.with_columns([
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.date().alias("dia_op"),
        (pl.col("ny_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("ny_dt").dt.minute().cast(pl.Int32)).alias("min_dia"),
        pl.when((pl.col("high") - pl.col("low")) > 0)
        .then(pl.col("volume") * (((pl.col("close") - pl.col("low")) - (pl.col("high") - pl.col("close"))) / (pl.col("high") - pl.col("low"))))
        .otherwise(0.0)
        .alias("delta_vol"),
    ]).filter((pl.col("dia_op").dt.weekday() <= 5) & (pl.col("dia_op").dt.year() >= anio_inicio)).with_columns([
        pl.col("dia_op").dt.year().alias("anio"),
        pl.col("dia_op").dt.quarter().alias("trimestre"),
    ]).sort("ny_dt")

    df = df.with_columns([
        pl.col("delta_vol").cum_sum().over("dia_op").alias("cvd_dia"),
        pl.col("volume").rolling_mean(window_size=20).shift(1).alias("vol_sma20"),
        pl.col("close").ewm_mean(span=200).shift(1).alias("ema200_1m"),
    ])

    df_atr = (
        df.group_by_dynamic("ny_dt", every="1h")
        .agg([pl.col("high").max().alias("h_1h"), pl.col("low").min().alias("l_1h")])
        .with_columns((pl.col("h_1h") - pl.col("l_1h")).rolling_mean(window_size=14).shift(1).alias("atr_1h"))
        .select(["ny_dt", "atr_1h"])
    )
    df = df.join_asof(df_atr, on="ny_dt", strategy="backward")

    diario = (
        df.group_by("dia_op", maintain_order=True)
        .agg([
            pl.col("open").first().alias("d_open"),
            pl.col("close").last().alias("d_close"),
            pl.col("anio").first().alias("anio"),
            pl.col("trimestre").first().alias("trimestre"),
        ])
        .sort("dia_op")
    )
    trim_ini = diario.group_by(["anio", "trimestre"], maintain_order=True).agg(pl.col("d_open").first().alias("trim_open"))
    diario = diario.join(trim_ini, on=["anio", "trimestre"], how="left").with_columns(
        (pl.col("d_close").shift(1) > pl.col("trim_open")).alias("trim_alcista")
    )

    df_1m = df.join(diario.select(["dia_op", "trim_alcista"]), on="dia_op", how="inner").drop_nulls(
        subset=["atr_1h", "vol_sma20", "ema200_1m", "trim_alcista"]
    ).sort("ny_dt")
# ================= FIN SECCIÓN 1 =================
# ================= SECCIÓN 2: EJECUCIÓN 1M BARRIDO ORB 15M + BREAKEVEN POSITIVO =================
    dias_noticias = obtener_dias_noticias_macro(anio_inicio, 2027) if filtrar_noticias else set()
    costo_spread_pts = slippage_ticks * tick
    valor_tick_usd = max(tick * valor_punto_usd, 1e-6)
    ticks_be_positivo = slippage_ticks + math.ceil(comision_rt_usd / valor_tick_usd) + 1

    trades = []
    for dia_key, sub in df_1m.group_by("dia_op", maintain_order=True):
        if len(sub) < 600:
            continue

        fecha_hoy = dia_key[0]
        if fecha_hoy in dias_noticias:
            continue

        o = sub["open"].to_numpy()
        h = sub["high"].to_numpy()
        l = sub["low"].to_numpy()
        c = sub["close"].to_numpy()
        vol = sub["volume"].to_numpy()
        vol_sma = sub["vol_sma20"].to_numpy()
        cvd = sub["cvd_dia"].to_numpy()
        ema200 = sub["ema200_1m"].to_numpy()
        atr = sub["atr_1h"].to_numpy()
        min_d = sub["min_dia"].to_numpy()
        dts = sub["ny_dt"].to_list()
        trim_alc = bool(sub["trim_alcista"][0])

        idx_orb = np.where((min_d >= 570) & (min_d <= 584))[0]
        idx_busqueda = np.where((min_d >= 585) & (min_d <= 750))[0]
        idx_cierre_arr = np.where((min_d >= 570) & (min_d <= 955))[0]
        if len(idx_orb) < 10 or len(idx_busqueda) < 15 or len(idx_cierre_arr) == 0:
            continue

        niv_h = float(h[idx_orb].max())
        niv_l = float(l[idx_orb].min())
        i_fin = int(idx_cierre_arr[-1])

        barrio_arriba, barrio_abajo = False, False
        max_sweep, min_sweep = niv_h, niv_l

        for i in idx_busqueda:
            if h[i] > niv_h:
                barrio_arriba, max_sweep = True, max(max_sweep, float(h[i]))
            if l[i] < niv_l:
                barrio_abajo, min_sweep = True, min(min_sweep, float(l[i]))

            if i < 3 or i >= i_fin:
                continue

            atr_val = max(float(atr[i]), tick)
            if not (vol[i] > 1.3 * vol_sma[i]):
                continue

            dir_op, ent, sl = None, 0.0, 0.0
            if barrio_abajo and c[i] > niv_l and c[i] > o[i] and cvd[i] > cvd[i - 2]:
                sl_c = min_sweep - tick
                if (4 * tick) <= (float(c[i]) - sl_c) <= (1.2 * atr_val):
                    dir_op, ent, sl = "COMPRA", float(c[i]), sl_c
            elif barrio_arriba and c[i] < niv_h and c[i] < o[i] and cvd[i] < cvd[i - 2]:
                sl_c = max_sweep + tick
                if (4 * tick) <= (sl_c - float(c[i])) <= (1.2 * atr_val):
                    dir_op, ent, sl = "VENTA", float(c[i]), sl_c

            if dir_op is None:
                continue

            ok_ema = (ent > ema200[i]) if dir_op == "COMPRA" else (ent < ema200[i])
            ok_trim = (trim_alc if dir_op == "COMPRA" else not trim_alc)
            if not (ok_ema and ok_trim):
                continue

            riesgo_pts = abs(ent - sl)
            tp1 = (ent + riesgo_pts) if dir_op == "COMPRA" else (ent - riesgo_pts)
            tp2 = (ent + 2.0 * riesgo_pts) if dir_op == "COMPRA" else (ent - 2.0 * riesgo_pts)
            nivel_sl_be = (ent + ticks_be_positivo * tick) if dir_op == "COMPRA" else (ent - ticks_be_positivo * tick)

            sl_din, be_on, salio, pts_brutos, motivo = sl, False, False, 0.0, "ORB15_CIERRE_1555"
            for m in range(int(i) + 1, i_fin + 1):
                if dir_op == "COMPRA":
                    if l[m] <= sl_din:
                        pts_brutos, salio = sl_din - ent, True
                        motivo = "ORB15_BREAKEVEN_PROFIT" if be_on else "ORB15_SL"
                        break
                    if not be_on and h[m] >= tp1:
                        sl_din, be_on = nivel_sl_be, True
                        if c[m] <= sl_din:
                            pts_brutos, salio, motivo = sl_din - ent, True, "ORB15_BREAKEVEN_PROFIT"
                            break
                    if h[m] >= tp2:
                        pts_brutos, salio, motivo = tp2 - ent, True, "ORB15_TP_1A2"
                        break
                else:
                    if h[m] >= sl_din:
                        pts_brutos, salio = ent - sl_din, True
                        motivo = "ORB15_BREAKEVEN_PROFIT" if be_on else "ORB15_SL"
                        break
                    if not be_on and l[m] <= tp1:
                        sl_din, be_on = nivel_sl_be, True
                        if c[m] >= sl_din:
                            pts_brutos, salio, motivo = ent - sl_din, True, "ORB15_BREAKEVEN_PROFIT"
                            break
                    if l[m] <= tp2:
                        pts_brutos, salio, motivo = ent - tp2, True, "ORB15_TP_1A2"
                        break

            if not salio:
                pts_brutos = (float(c[i_fin]) - ent) if dir_op == "COMPRA" else (ent - float(c[i_fin]))

            pts_netos = pts_brutos - costo_spread_pts
            usd_neto = round(float((pts_netos * valor_punto_usd) - comision_rt_usd), 2)
            r_neto = round(float(pts_netos / riesgo_pts), 2)

            trades.append({
                "fecha": dts[i].strftime("%Y-%m-%d %H:%M"),
                "tipo": f"{dir_op}_{motivo}",
                "res": "TP" if usd_neto > 0 else "SL",
                "r": r_neto,
                "puntos_netos": round(float(pts_netos), 2),
                "pnl_real_usd": usd_neto,
            })
            break

    return trades
# ================= FIN SECCIÓN 2 =================
