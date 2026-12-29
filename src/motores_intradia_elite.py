# ================= SECCIÓN 1 DE 2: MOTOR 2 (S11 MOMENTUM APERTURA 30M FRACTAL + CVD) =================
import math
import numpy as np
import polars as pl

def simular_motor2_momentum_30m_ui(
    ruta_parquet: str,
    tick: float,
    anio_inicio: int = 2020,
    valor_punto_usd: float = 0.20,
    comision_rt_usd: float = 0.44,
    slippage_ticks: int = 2,
):
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")

    df = df.with_columns([
        pl.col("ny_dt").dt.date().alias("fecha"),
        (pl.col("ny_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("ny_dt").dt.minute().cast(pl.Int32)).alias("min_dia"),
        pl.col("ny_dt").dt.weekday().alias("dia_sem"),
        pl.col("ny_dt").dt.year().alias("anio"),
        pl.col("ny_dt").dt.month().alias("mes"),
        pl.col("ny_dt").dt.quarter().alias("trimestre"),
        (pl.col("ny_dt").dt.iso_year().cast(pl.Utf8) + "_" + pl.col("ny_dt").dt.week().cast(pl.Utf8)).alias("semana_id"),
        pl.when((pl.col("high") - pl.col("low")) > 0)
        .then(pl.col("volume") * (((pl.col("close") - pl.col("low")) - (pl.col("high") - pl.col("close"))) / (pl.col("high") - pl.col("low"))))
        .otherwise(0.0)
        .alias("delta_vol"),
    ]).filter((pl.col("dia_sem") <= 5) & (pl.col("anio") >= max(2010, anio_inicio - 1))).sort("ny_dt")

    df = df.with_columns(pl.col("close").ewm_mean(span=200).shift(1).alias("ema200_1m"))

    df_spot = df.filter((pl.col("min_dia") >= 570) & (pl.col("min_dia") <= 959)).sort("ny_dt")
    df_spot = df_spot.with_columns(pl.col("delta_vol").cum_sum().over("fecha").alias("cvd_spot"))

    diario = (
        df_spot.group_by("fecha", maintain_order=True)
        .agg([
            pl.col("open").first().alias("s_open"),
            pl.col("close").last().alias("s_close"),
            pl.col("semana_id").first().alias("semana_id"),
            pl.col("anio").first().alias("anio"),
            pl.col("mes").first().alias("mes"),
            pl.col("trimestre").first().alias("trimestre"),
            pl.len().alias("n_min"),
        ])
        .filter(pl.col("n_min") >= 300)
        .sort("fecha")
        .with_columns(pl.col("s_close").shift(1).alias("prev_s_close"))
    )

    sem_ini = diario.group_by("semana_id", maintain_order=True).agg(pl.col("s_open").first().alias("sem_open"))
    mes_ini = diario.group_by(["anio", "mes"], maintain_order=True).agg(pl.col("s_open").first().alias("mes_open"))
    trim_ini = diario.group_by(["anio", "trimestre"], maintain_order=True).agg(pl.col("s_open").first().alias("trim_open"))

    diario = (
        diario.join(sem_ini, on="semana_id", how="left")
        .join(mes_ini, on=["anio", "mes"], how="left")
        .join(trim_ini, on=["anio", "trimestre"], how="left")
        .with_columns([
            (pl.col("prev_s_close") > pl.col("sem_open")).alias("sem_alcista"),
            (pl.col("prev_s_close") > pl.col("mes_open")).alias("mes_alcista"),
            (pl.col("prev_s_close") > pl.col("trim_open")).alias("trim_alcista"),
        ])
        .filter(pl.col("anio") >= anio_inicio)
        .drop_nulls(subset=["prev_s_close", "sem_open", "mes_open", "trim_open"])
    )

    df_final = df_spot.join(
        diario.select(["fecha", "sem_alcista", "mes_alcista", "trim_alcista"]), on="fecha", how="inner"
    ).drop_nulls(subset=["ema200_1m"]).sort("ny_dt")

    costo_spread_pts = slippage_ticks * tick
    valor_tick_usd = max(tick * valor_punto_usd, 1e-6)
    ticks_be_positivo = slippage_ticks + math.ceil(comision_rt_usd / valor_tick_usd) + 1

    trades = []
    for _, sub in df_final.group_by("fecha", maintain_order=True):
        if len(sub) < 300:
            continue

        h, l, c = sub["high"].to_numpy(), sub["low"].to_numpy(), sub["close"].to_numpy()
        cvd, ema200 = sub["cvd_spot"].to_numpy(), sub["ema200_1m"].to_numpy()
        min_d = sub["min_dia"].to_numpy()
        dts = sub["ny_dt"].to_list()

        f_alc = bool(sub["sem_alcista"][0]) and bool(sub["mes_alcista"][0]) and bool(sub["trim_alcista"][0])
        f_baj = (not bool(sub["sem_alcista"][0])) and (not bool(sub["mes_alcista"][0])) and (not bool(sub["trim_alcista"][0]))

        idx_30m = np.where((min_d >= 570) & (min_d <= 599))[0]
        idx_cierre = np.where(min_d <= 955)[0]
        if len(idx_30m) < 25 or len(idx_cierre) == 0:
            continue

        i30 = int(idx_30m[-1])
        i_fin = int(idx_cierre[-1])
        if i30 >= i_fin:
            continue

        h30, l30, c30 = float(h[idx_30m].max()), float(l[idx_30m].min()), float(c[i30])
        rng30 = max(h30 - l30, tick)

        dir_op, ent, sl = None, 0.0, 0.0
        if f_alc and ((c30 - l30) / rng30) >= 0.75 and cvd[i30] > 0 and c30 > ema200[i30]:
            dir_op, ent, sl = "COMPRA", c30, l30 - tick
        elif f_baj and ((h30 - c30) / rng30) >= 0.75 and cvd[i30] < 0 and c30 < ema200[i30]:
            dir_op, ent, sl = "VENTA", c30, h30 + tick

        if dir_op is None:
            continue

        riesgo = abs(ent - sl)
        if riesgo < 4 * tick:
            continue

        tp1 = (ent + riesgo) if dir_op == "COMPRA" else (ent - riesgo)
        tp2 = (ent + 2.0 * riesgo) if dir_op == "COMPRA" else (ent - 2.0 * riesgo)
        sl_be = (ent + ticks_be_positivo * tick) if dir_op == "COMPRA" else (ent - ticks_be_positivo * tick)

        sl_din, be_on, salio, pts_b, motivo = sl, False, False, 0.0, "S11_CIERRE_1555"
        for m in range(i30 + 1, i_fin + 1):
            if dir_op == "COMPRA":
                if l[m] <= sl_din:
                    pts_b, salio = sl_din - ent, True
                    motivo = "S11_BREAKEVEN_PROFIT" if be_on else "S11_SL"
                    break
                if not be_on and h[m] >= tp1:
                    sl_din, be_on = sl_be, True
                    if c[m] <= sl_din:
                        pts_b, salio, motivo = sl_din - ent, True, "S11_BREAKEVEN_PROFIT"
                        break
                if h[m] >= tp2:
                    pts_b, salio, motivo = tp2 - ent, True, "S11_TP_1A2"
                    break
            else:
                if h[m] >= sl_din:
                    pts_b, salio = ent - sl_din, True
                    motivo = "S11_BREAKEVEN_PROFIT" if be_on else "S11_SL"
                    break
                if not be_on and l[m] <= tp1:
                    sl_din, be_on = sl_be, True
                    if c[m] >= sl_din:
                        pts_b, salio, motivo = ent - sl_din, True, "S11_BREAKEVEN_PROFIT"
                        break
                if l[m] <= tp2:
                    pts_b, salio, motivo = ent - tp2, True, "S11_TP_1A2"
                    break

        if not salio:
            pts_b = (float(c[i_fin]) - ent) if dir_op == "COMPRA" else (ent - float(c[i_fin]))

        pts_netos = pts_b - costo_spread_pts
        usd_neto = round(float((pts_netos * valor_punto_usd) - comision_rt_usd), 2)
        trades.append({
            "fecha": dts[i30].strftime("%Y-%m-%d %H:%M"),
            "tipo": f"{dir_op}_{motivo}",
            "res": "TP" if usd_neto > 0 else "SL",
            "r": round(float(pts_netos / riesgo), 2),
            "puntos_netos": round(float(pts_netos), 2),
            "pnl_real_usd": usd_neto,
        })

    return trades
# ================= FIN SECCIÓN 1 DE 2 =================
# ================= SECCIÓN 2 DE 2: MOTOR 3 (ESTACIONAL BIDIRECCIONAL 13 DÍAS ÉLITE) =================
DIAS_ELITE_COMPRA = {
    (1, 4): "Ene_D04", (4, 9): "Abr_D09", (5, 6): "May_D06", (5, 10): "May_D10",
    (5, 16): "May_D16", (8, 21): "Ago_D21", (10, 3): "Oct_D03", (11, 9): "Nov_D09",
}
DIAS_ELITE_VENTA = {
    (2, 17): "Feb_D17", (4, 14): "Abr_D14", (9, 21): "Sep_D21", (11, 7): "Nov_D07", (12, 19): "Dic_D19",
}

def simular_motor3_estacional_ui(
    ruta_parquet: str,
    tick: float,
    anio_inicio: int = 2010,
    valor_punto_usd: float = 0.20,
    comision_rt_usd: float = 0.44,
    slippage_ticks: int = 2,
):
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")

    df = df.with_columns([
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.date().alias("dia_op"),
        (pl.col("ny_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("ny_dt").dt.minute().cast(pl.Int32)).alias("min_ny"),
    ]).filter((pl.col("dia_op").dt.weekday() <= 5) & (pl.col("dia_op").dt.year() >= max(2010, anio_inicio - 1))).with_columns([
        pl.col("dia_op").dt.year().alias("anio"),
        pl.col("dia_op").dt.month().alias("mes"),
    ]).sort("ny_dt")

    diario = (
        df.group_by("dia_op", maintain_order=True)
        .agg([
            pl.col("anio").first().alias("anio"),
            pl.col("mes").first().alias("mes"),
            pl.col("high").max().alias("d_high"),
            pl.col("low").min().alias("d_low"),
            pl.len().alias("n_min"),
        ])
        .filter(pl.col("n_min") >= 600)
        .sort("dia_op")
        .with_columns([
            (pl.col("d_high") - pl.col("d_low")).rolling_mean(window_size=14).shift(1).alias("atr_diario"),
            pl.col("d_high").shift(1).alias("prev_day_high"),
            pl.col("d_low").shift(1).alias("prev_day_low"),
            pl.col("dia_op").cum_count().over(["anio", "mes"]).alias("num_dia_mes"),
        ])
        .filter(pl.col("anio") >= anio_inicio)
        .drop_nulls(subset=["atr_diario", "prev_day_high", "prev_day_low"])
    )

    df_manana = (
        df.filter((pl.col("min_ny") >= 570) & (pl.col("min_ny") <= 719))
        .join(
            diario.select(["dia_op", "anio", "mes", "num_dia_mes", "prev_day_high", "prev_day_low", "atr_diario"]),
            on=["dia_op", "anio", "mes"],
            how="inner",
        )
        .sort("ny_dt")
    )

    costo_spread_pts = slippage_ticks * tick
    trades = []

    for _, sub in df_manana.group_by("dia_op", maintain_order=True):
        if len(sub) < 100:
            continue

        clave = (int(sub["mes"][0]), int(sub["num_dia_mes"][0]))
        if clave not in DIAS_ELITE_COMPRA and clave not in DIAS_ELITE_VENTA:
            continue

        o, h, l, c = sub["open"].to_numpy(), sub["high"].to_numpy(), sub["low"].to_numpy(), sub["close"].to_numpy()
        dts = sub["ny_dt"].to_list()
        prev_dh, prev_dl = float(sub["prev_day_high"][0]), float(sub["prev_day_low"][0])
        atr_d = max(float(sub["atr_diario"][0]), 10 * tick)

        ent = float(o[0])
        salio_sl, pts_b = False, 0.0

        if clave in DIAS_ELITE_COMPRA:
            sl = max(prev_dl - tick, ent - (1.0 * atr_d))
            riesgo = ent - sl
            if riesgo < 4 * tick:
                continue
            for idx in range(len(sub)):
                if l[idx] <= sl:
                    pts_b, salio_sl = sl - ent, True; break
            if not salio_sl:
                pts_b = float(c[-1]) - ent
            etq_tipo = f"COMPRA_{DIAS_ELITE_COMPRA[clave]}_{'SL' if salio_sl else 'CIERRE_1159'}"
        else:
            sl = min(prev_dh + tick, ent + (1.0 * atr_d))
            riesgo = sl - ent
            if riesgo < 4 * tick:
                continue
            for idx in range(len(sub)):
                if h[idx] >= sl:
                    pts_b, salio_sl = ent - sl, True; break
            if not salio_sl:
                pts_b = ent - float(c[-1])
            etq_tipo = f"VENTA_{DIAS_ELITE_VENTA[clave]}_{'SL' if salio_sl else 'CIERRE_1159'}"

        pts_netos = pts_b - costo_spread_pts
        usd_neto = round(float((pts_netos * valor_punto_usd) - comision_rt_usd), 2)
        trades.append({
            "fecha": dts[0].strftime("%Y-%m-%d %H:%M"),
            "tipo": etq_tipo,
            "res": "TP" if usd_neto > 0 else "SL",
            "r": round(float(pts_netos / riesgo), 2),
            "puntos_netos": round(float(pts_netos), 2),
            "pnl_real_usd": usd_neto,
        })

    return trades
# ================= FIN SECCIÓN 2 DE 2 =================


# ================= SECCIÓN 3 DE 3: MOTOR 4 WALK-FORWARD DÍA COMPLETO 1M =================
def simular_motor4_walkforward_1m_ui(
    ruta_parquet: str,
    tick: float,
    anio_inicio: int = 2020,
    valor_punto_usd: float = 0.20,
    comision_rt_usd: float = 0.44,
    slippage_ticks: int = 2,
):
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")

    df = df.with_columns(
        (pl.col("ny_dt") + pl.duration(hours=6)).alias("dt_op")
    ).with_columns([
        pl.col("dt_op").dt.date().alias("dia_op"),
        pl.col("dt_op").dt.weekday().alias("dia_sem"),
        pl.col("dt_op").dt.year().alias("anio"),
        pl.col("dt_op").dt.month().alias("mes"),
        pl.col("dt_op").dt.quarter().alias("trimestre"),
    ]).filter((pl.col("dia_sem") <= 5) & (pl.col("anio") >= 2010)).with_columns(
        pl.when(pl.col("mes") <= 6).then(1).otherwise(2).alias("semestre")
    ).sort("ny_dt")

    diario = (
        df.group_by("dia_op", maintain_order=True)
        .agg([
            pl.col("anio").first().alias("anio"),
            pl.col("semestre").first().alias("semestre"),
            pl.col("trimestre").first().alias("trimestre"),
            pl.col("mes").first().alias("mes"),
            pl.col("open").first().alias("d_open"),
            pl.col("high").max().alias("d_high"),
            pl.col("low").min().alias("d_low"),
            pl.col("close").last().alias("d_close"),
            pl.len().alias("n_min"),
        ])
        .filter(pl.col("n_min") >= 600)
        .sort("dia_op")
        .with_columns([
            pl.col("dia_op").cum_count().over(["anio", "mes"]).alias("dia_habil"),
            (pl.col("d_close") > pl.col("d_open")).alias("es_verde"),
            pl.col("d_close").shift(1).alias("prev_close"),
            pl.col("d_high").shift(1).alias("prev_high"),
            pl.col("d_low").shift(1).alias("prev_low"),
            (pl.col("d_high") - pl.col("d_low")).rolling_mean(window_size=14).shift(1).alias("atr_d"),
        ])
        .filter(pl.col("dia_habil") <= 22)
    )

    ini_sem = diario.group_by(["anio", "semestre"], maintain_order=True).agg(pl.col("d_open").first().alias("open_sem"))
    ini_trim = diario.group_by(["anio", "trimestre"], maintain_order=True).agg(pl.col("d_open").first().alias("open_trim"))

    diario = (
        diario.join(ini_sem, on=["anio", "semestre"], how="left")
        .join(ini_trim, on=["anio", "trimestre"], how="left")
        .drop_nulls(subset=["prev_close", "open_sem", "open_trim", "atr_d"])
        .sort("dia_op")
    )

    minutos_por_dia = {k[0]: v for k, v in df.group_by("dia_op", maintain_order=True)}
    costo_spread_pts = slippage_ticks * tick

    anios_eval = sorted(diario.filter(pl.col("anio") >= max(2015, anio_inicio))["anio"].unique().to_list())
    trades = []

    for yr in anios_eval:
        hist_yr = (
            diario.filter(pl.col("anio") < yr)
            .group_by(["mes", "dia_habil"], maintain_order=True)
            .agg([pl.len().alias("n"), pl.col("es_verde").mean().alias("pv")])
            .filter(pl.col("n") >= 5)
        )
        mapa_yr = {(int(r["mes"]), int(r["dia_habil"])): ("COMPRA" if float(r["pv"]) >= 0.50 else "VENTA") for r in hist_yr.iter_rows(named=True)}

        for row in diario.filter(pl.col("anio") == yr).sort("dia_op").iter_rows(named=True):
            clave = (int(row["mes"]), int(row["dia_habil"]))
            d_op = row["dia_op"]
            if clave not in mapa_yr or d_op not in minutos_por_dia:
                continue

            dir_op = mapa_yr[clave]
            pc, o_sem, o_trim = float(row["prev_close"]), float(row["open_sem"]), float(row["open_trim"])
            ok_sem = (pc > o_sem) if dir_op == "COMPRA" else (pc < o_sem)
            ok_trim = (pc > o_trim) if dir_op == "COMPRA" else (pc < o_trim)
            if not (ok_sem and ok_trim):
                continue

            sub_1m = minutos_por_dia[d_op]
            o_arr, h_arr, l_arr, c_arr = sub_1m["open"].to_numpy(), sub_1m["high"].to_numpy(), sub_1m["low"].to_numpy(), sub_1m["close"].to_numpy()
            dts_arr = sub_1m["ny_dt"].to_list()

            ent = float(o_arr[0])
            atr_val = max(float(row["atr_d"]), 10 * tick)

            salio_sl, pts_b = False, 0.0
            if dir_op == "COMPRA":
                sl = max(float(row["prev_low"]) - tick, ent - atr_val)
                riesgo = ent - sl
                if riesgo < 4 * tick:
                    continue
                for m in range(len(sub_1m)):
                    if l_arr[m] <= sl:
                        pts_b, salio_sl = sl - ent, True
                        break
                if not salio_sl:
                    pts_b = float(c_arr[-1]) - ent
            else:
                sl = min(float(row["prev_high"]) + tick, ent + atr_val)
                riesgo = sl - ent
                if riesgo < 4 * tick:
                    continue
                for m in range(len(sub_1m)):
                    if h_arr[m] >= sl:
                        pts_b, salio_sl = ent - sl, True
                        break
                if not salio_sl:
                    pts_b = ent - float(c_arr[-1])

            pts_netos = pts_b - costo_spread_pts
            usd_neto = round(float((pts_netos * valor_punto_usd) - comision_rt_usd), 2)
            motivo = f"{dir_op}_M{clave[0]:02d}D{clave[1]:02d}_{'SL_1M' if salio_sl else 'CIERRE_1659'}"

            trades.append({
                "fecha": dts_arr[0].strftime("%Y-%m-%d %H:%M"),
                "tipo": motivo,
                "res": "TP" if usd_neto > 0 else "SL",
                "r": round(float(pts_netos / riesgo), 2),
                "puntos_netos": round(float(pts_netos), 2),
                "pnl_real_usd": usd_neto,
            })

    return trades


# ================= SECCIÓN 4 DE 4: MOTOR 5 GEMELO FRACTAL KNN (ESCANEO 09:29 NY | 1M) =================
def _preparar_huellas_knn(ruta_parquet: str):
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")

    df = df.with_columns([
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.date().alias("dia_op"),
        (pl.col("ny_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("ny_dt").dt.minute().cast(pl.Int32)).alias("min_ny"),
        (((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0) * pl.col("volume")).alias("pv"),
        pl.when((pl.col("high") - pl.col("low")) > 0)
        .then(pl.col("volume") * (((pl.col("close") - pl.col("low")) - (pl.col("high") - pl.col("close"))) / (pl.col("high") - pl.col("low"))))
        .otherwise(0.0)
        .alias("delta_vol"),
    ]).filter((pl.col("dia_op").dt.weekday() <= 5) & (pl.col("dia_op").dt.year() >= 2009)).with_columns([
        pl.col("dia_op").dt.year().alias("anio"),
        pl.col("dia_op").dt.month().alias("mes"),
        pl.col("dia_op").dt.quarter().alias("trimestre"),
        (pl.col("dia_op").dt.iso_year().cast(pl.Utf8) + "_" + pl.col("dia_op").dt.week().cast(pl.Utf8)).alias("semana_id"),
    ]).sort("ny_dt")

    df_pre = (
        df.filter((pl.col("min_ny") >= 1080) | (pl.col("min_ny") <= 569))
        .group_by("dia_op", maintain_order=True)
        .agg([
            pl.col("anio").first().alias("anio"),
            pl.col("mes").first().alias("mes"),
            pl.col("trimestre").first().alias("trimestre"),
            pl.col("semana_id").first().alias("semana_id"),
            pl.col("open").first().alias("pre_open"),
            pl.col("high").max().alias("pre_high"),
            pl.col("low").min().alias("pre_low"),
            pl.col("close").last().alias("pre_close"),
            pl.col("volume").sum().alias("pre_vol"),
            pl.col("pv").sum().alias("pre_pv"),
            pl.col("delta_vol").sum().alias("pre_cvd"),
            pl.len().alias("n_pre"),
        ])
        .filter(pl.col("n_pre") >= 200)
    )

    df_ny = (
        df.filter((pl.col("min_ny") >= 570) & (pl.col("min_ny") <= 955))
        .group_by("dia_op", maintain_order=True)
        .agg([
            pl.col("open").first().alias("ny_open"),
            pl.col("high").max().alias("ny_high"),
            pl.col("low").min().alias("ny_low"),
            pl.col("close").last().alias("ny_close"),
            pl.len().alias("n_ny"),
        ])
        .filter(pl.col("n_ny") >= 300)
    )

    base = (
        df_pre.join(df_ny, on="dia_op", how="inner").sort("dia_op")
        .with_columns([
            (pl.col("ny_high") - pl.col("ny_low")).rolling_mean(window_size=14).shift(1).alias("atr_14"),
            pl.col("pre_vol").rolling_mean(window_size=20).shift(1).alias("vol_prom_20"),
            pl.col("ny_close").shift(1).alias("prev_ny_close"),
        ])
        .drop_nulls(subset=["atr_14", "vol_prom_20", "prev_ny_close"])
    )

    sem_ini = base.group_by("semana_id", maintain_order=True).agg(pl.col("pre_open").first().alias("sem_open"))
    mes_ini = base.group_by(["anio", "mes"], maintain_order=True).agg(pl.col("pre_open").first().alias("mes_open"))
    trim_ini = base.group_by(["anio", "trimestre"], maintain_order=True).agg(pl.col("pre_open").first().alias("trim_open"))

    base = (
        base.join(sem_ini, on="semana_id", how="left")
        .join(mes_ini, on=["anio", "mes"], how="left")
        .join(trim_ini, on=["anio", "trimestre"], how="left")
        .filter(pl.col("anio") >= 2010).sort("dia_op")
    )
    return df, base

def simular_motor5_gemelo_fractal_ui(
    ruta_parquet: str,
    tick: float,
    anio_inicio: int = 2020,
    umbral_dist: float = 0.65,
    valor_punto_usd: float = 0.20,
    comision_rt_usd: float = 0.44,
    slippage_ticks: int = 2,
):
    df, base = _preparar_huellas_knn(ruta_parquet)
    fechas, anios, vectores, pts_ny_real, atr_arr = [], [], [], [], []
    for r in base.iter_rows(named=True):
        atr = max(float(r["atr_14"]), 1.0)
        v_prom = max(float(r["vol_prom_20"]), 1.0)
        pre_o, pre_h, pre_l, pre_c = float(r["pre_open"]), float(r["pre_high"]), float(r["pre_low"]), float(r["pre_close"])
        rng_pre = max(pre_h - pre_l, 0.25)
        vwap_pre = float(r["pre_pv"]) / max(float(r["pre_vol"]), 1.0)
        cvd_norm = float(r["pre_cvd"]) / max(float(r["pre_vol"]), 1.0)
        vec = np.array([
            (pre_c - pre_o) / atr, (pre_h - pre_l) / atr, (pre_c - pre_l) / rng_pre,
            (pre_c - vwap_pre) / atr, np.log1p(float(r["pre_vol"]) / v_prom),
            cvd_norm,
            ((pre_c - float(r["sem_open"])) / atr) * 0.5,
            ((pre_c - float(r["mes_open"])) / atr) * 0.35,
            ((pre_c - float(r["trim_open"])) / atr) * 0.25,
        ], dtype=np.float64)
        fechas.append(r["dia_op"]); anios.append(int(r["anio"])); vectores.append(vec)
        pts_ny_real.append(float(r["ny_close"]) - float(r["ny_open"])); atr_arr.append(atr)

    anios_np, X_np, pts_np, atrs_np = np.array(anios), np.vstack(vectores), np.array(pts_ny_real), np.array(atr_arr)
    df_spot = df.filter((pl.col("anio") >= max(2015, anio_inicio)) & (pl.col("min_ny") >= 570) & (pl.col("min_ny") <= 955)).sort("ny_dt")
    minutos_por_dia = {k[0]: v for k, v in df_spot.group_by("dia_op", maintain_order=True)}
    costo_spread_pts = slippage_ticks * tick
    trades = []

    for yr in sorted(list(set(a for a in anios if a >= max(2015, anio_inicio)))):
        mask_tr = anios_np < yr
        if np.sum(mask_tr) < 200: continue
        X_tr, pts_tr, atrs_tr = X_np[mask_tr], pts_np[mask_tr], atrs_np[mask_tr]
        fechas_tr = [fechas[k] for k in range(len(fechas)) if mask_tr[k]]
        mu = np.mean(X_tr, axis=0)
        sigma = np.where(np.std(X_tr, axis=0) > 1e-6, np.std(X_tr, axis=0), 1.0)
        X_tr_norm = (X_tr - mu) / sigma

        for i in np.where(anios_np == yr)[0]:
            f_hoy = fechas[i]
            if f_hoy not in minutos_por_dia: continue
            dists = np.linalg.norm(X_tr_norm - ((X_np[i] - mu) / sigma), axis=1)
            idx_g1 = int(np.argmin(dists))
            dist_g1 = float(dists[idx_g1])
            if dist_g1 > umbral_dist: continue

            atr_hoy = max(float(atrs_np[i]), 10 * tick)
            pts_g1_raw = float(pts_tr[idx_g1])
            tp_proy_pts = (abs(pts_g1_raw) / max(float(atrs_tr[idx_g1]), 1.0)) * atr_hoy
            dir_op = "COMPRA" if pts_g1_raw >= 0 else "VENTA"
            sl_pts = 0.50 * atr_hoy

            sub_1m = minutos_por_dia[f_hoy]
            o_a, h_a, l_a, c_a = sub_1m["open"].to_numpy(), sub_1m["high"].to_numpy(), sub_1m["low"].to_numpy(), sub_1m["close"].to_numpy()
            ent = float(o_a[0])
            salio, pts_b, motivo = False, 0.0, "CIERRE_1555"

            if dir_op == "COMPRA":
                sl_p, tp_p = ent - sl_pts, ent + max(tp_proy_pts, 8 * tick)
                for m in range(len(sub_1m)):
                    if l_a[m] <= sl_p: pts_b, salio, motivo = sl_p - ent, True, "SL_0.5ATR"; break
                    if h_a[m] >= tp_p: pts_b, salio, motivo = tp_p - ent, True, "TP_GEMELO"; break
                if not salio: pts_b = float(c_a[-1]) - ent
            else:
                sl_p, tp_p = ent + sl_pts, ent - max(tp_proy_pts, 8 * tick)
                for m in range(len(sub_1m)):
                    if h_a[m] >= sl_p: pts_b, salio, motivo = ent - sl_p, True, "SL_0.5ATR"; break
                    if l_a[m] <= tp_p: pts_b, salio, motivo = ent - tp_p, True, "TP_GEMELO"; break
                if not salio: pts_b = ent - float(c_a[-1])

            pts_netos = pts_b - costo_spread_pts
            usd_neto = round(float((pts_netos * valor_punto_usd) - comision_rt_usd), 2)
            trades.append({
                "fecha": sub_1m["ny_dt"][0].strftime("%Y-%m-%d %H:%M"),
                "tipo": f"{dir_op}_KNN({fechas_tr[idx_g1]}|D={dist_g1:.2f})_{motivo}",
                "res": "TP" if usd_neto > 0 else "SL",
                "r": round(float(pts_netos / sl_pts), 2),
                "puntos_netos": round(float(pts_netos), 2),
                "pnl_real_usd": usd_neto,
            })
    return trades


# ================= SECCIÓN 5 DE 5: MOTOR 6 RANGO CONTENIDO (ASIA > 0.60 ATR + LONDRES INSIDE) =================
def simular_motor6_rango_contenido_ui(
    ruta_parquet: str,
    tick: float,
    anio_inicio: int = 2010,
    valor_punto_usd: float = 0.20,
    comision_rt_usd: float = 0.44,
    slippage_ticks: int = 2,
):
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")

    df = df.with_columns([
        (pl.col("ny_dt") + pl.duration(hours=6)).alias("dt_op"),
        (pl.col("ny_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("ny_dt").dt.minute().cast(pl.Int32)).alias("min_ny"),
    ]).with_columns([
        pl.col("dt_op").dt.date().alias("dia_op"),
        pl.col("dt_op").dt.weekday().alias("dia_sem"),
        pl.col("dt_op").dt.year().alias("anio"),
        pl.col("dt_op").dt.month().alias("mes"),
        pl.col("dt_op").dt.quarter().alias("trimestre"),
        (pl.col("dt_op").dt.iso_year().cast(pl.Utf8) + "_" + pl.col("dt_op").dt.week().cast(pl.Utf8)).alias("semana_id"),
    ]).filter((pl.col("dia_sem") <= 5) & (pl.col("anio") >= max(2009, anio_inicio - 1))).sort("ny_dt")

    asia = (
        df.filter((pl.col("min_ny") >= 1080) | (pl.col("min_ny") < 120))
        .group_by("dia_op", maintain_order=True)
        .agg([pl.col("open").first().alias("dia_o"), pl.col("high").max().alias("asia_h"), pl.col("low").min().alias("asia_l"), pl.col("volume").sum().alias("asia_v"), pl.len().alias("n_a")])
        .filter(pl.col("n_a") >= 60)
    )
    londres = (
        df.filter((pl.col("min_ny") >= 120) & (pl.col("min_ny") < 480))
        .group_by("dia_op", maintain_order=True)
        .agg([pl.col("high").max().alias("lon_h"), pl.col("low").min().alias("lon_l"), pl.col("volume").sum().alias("lon_v"), pl.len().alias("n_l")])
        .filter(pl.col("n_l") >= 60)
    )
    pre_0929 = (
        df.filter((pl.col("min_ny") >= 1080) | (pl.col("min_ny") <= 569))
        .group_by("dia_op", maintain_order=True)
        .agg([pl.col("close").last().alias("c_0929")])
    )
    ny = (
        df.filter((pl.col("min_ny") >= 570) & (pl.col("min_ny") <= 955))
        .group_by("dia_op", maintain_order=True)
        .agg([
            pl.col("anio").first().alias("anio"), pl.col("mes").first().alias("mes"),
            pl.col("trimestre").first().alias("trimestre"), pl.col("semana_id").first().alias("semana_id"),
            pl.col("high").max().alias("ny_h"), pl.col("low").min().alias("ny_l"), pl.len().alias("n_ny"),
        ])
        .filter(pl.col("n_ny") >= 300).sort("dia_op")
        .with_columns((pl.col("ny_h") - pl.col("ny_l")).rolling_mean(window_size=14).shift(1).alias("atr_14"))
        .drop_nulls(subset=["atr_14"])
    )

    base = ny.join(asia, on="dia_op", how="inner").join(londres, on="dia_op", how="inner").join(pre_0929, on="dia_op", how="inner").sort("dia_op")
    sem_ini = base.group_by("semana_id", maintain_order=True).agg(pl.col("dia_o").first().alias("sem_o"))
    mes_ini = base.group_by(["anio", "mes"], maintain_order=True).agg(pl.col("dia_o").first().alias("mes_o"))
    trim_ini = base.group_by(["anio", "trimestre"], maintain_order=True).agg(pl.col("dia_o").first().alias("trim_o"))

    base = (
        base.join(sem_ini, on="semana_id", how="left")
        .join(mes_ini, on=["anio", "mes"], how="left")
        .join(trim_ini, on=["anio", "trimestre"], how="left")
        .filter(pl.col("anio") >= anio_inicio).sort("dia_op")
    )

    df_spot = df.filter((pl.col("anio") >= anio_inicio) & (pl.col("min_ny") >= 570) & (pl.col("min_ny") <= 955)).sort("ny_dt")
    minutos_dia = {k[0]: v for k, v in df_spot.group_by("dia_op", maintain_order=True)}
    costo_spread_pts = slippage_ticks * tick
    trades = []

    for r in base.iter_rows(named=True):
        d_op = r["dia_op"]
        if d_op not in minutos_dia: continue
        atr = max(float(r["atr_14"]), 10 * tick)
        asia_h, asia_l = float(r["asia_h"]), float(r["asia_l"])
        lon_h, lon_l = float(r["lon_h"]), float(r["lon_l"])
        if lon_h > asia_h or lon_l < asia_l: continue
        if ((asia_h - asia_l) / atr) <= 0.60 or (float(r["lon_v"]) / max(float(r["asia_v"]), 1.0)) >= 1.20: continue

        c_0929 = float(r["c_0929"])
        frac_alc = (c_0929 > float(r["sem_o"])) and (c_0929 > float(r["mes_o"])) and (c_0929 > float(r["trim_o"]))
        frac_baj = (c_0929 < float(r["sem_o"])) and (c_0929 < float(r["mes_o"])) and (c_0929 < float(r["trim_o"]))
        if not (frac_alc or frac_baj): continue

        sub_1m = minutos_dia[d_op]
        o_a, h_a, l_a, c_a = sub_1m["open"].to_numpy(), sub_1m["high"].to_numpy(), sub_1m["low"].to_numpy(), sub_1m["close"].to_numpy()
        ent = float(o_a[0])
        dir_op = "COMPRA" if frac_alc else "VENTA"
        sl = (ent - 0.75 * atr) if dir_op == "COMPRA" else (ent + 0.75 * atr)
        salio, pts_b = False, 0.0

        if dir_op == "COMPRA":
            for m in range(len(sub_1m)):
                if l_a[m] <= sl: pts_b = sl - ent; salio = True; break
            if not salio: pts_b = float(c_a[-1]) - ent
        else:
            for m in range(len(sub_1m)):
                if h_a[m] >= sl: pts_b = ent - sl; salio = True; break
            if not salio: pts_b = ent - float(c_a[-1])

        pts_netos = pts_b - costo_spread_pts
        usd_neto = round(float((pts_netos * valor_punto_usd) - comision_rt_usd), 2)
        trades.append({
            "fecha": sub_1m["ny_dt"][0].strftime("%Y-%m-%d %H:%M"),
            "tipo": f"{dir_op}_RANGO_CONTENIDO_{'SL' if salio else 'CIERRE_1555'}",
            "res": "TP" if usd_neto > 0 else "SL",
            "r": round(float(pts_netos / (0.75 * atr)), 2),
            "puntos_netos": round(float(pts_netos), 2),
            "pnl_real_usd": usd_neto,
        })
    return trades


# ================= SECCIÓN 6 DE 6: MOTORES 7A Y 7B (2DA RUPTURA PRE-NY DIRECTA Y RELLENO FVG) =================
def simular_motor7_2da_ruptura_ui(
    ruta_parquet: str,
    tick: float,
    anio_inicio: int = 2010,
    usar_relleno_fvg: bool = True,
    valor_punto_usd: float = 0.20,
    comision_rt_usd: float = 0.44,
    slippage_ticks: int = 2,
):
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")

    df = df.with_columns([
        (pl.col("ny_dt") + pl.duration(hours=6)).alias("dt_op"),
        (pl.col("ny_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("ny_dt").dt.minute().cast(pl.Int32)).alias("min_ny"),
    ]).with_columns([
        pl.col("dt_op").dt.date().alias("dia_op"),
        pl.col("dt_op").dt.weekday().alias("dia_sem"),
        pl.col("dt_op").dt.year().alias("anio"),
        pl.col("dt_op").dt.month().alias("mes"),
        pl.col("dt_op").dt.quarter().alias("trimestre"),
        (pl.col("dt_op").dt.iso_year().cast(pl.Utf8) + "_" + pl.col("dt_op").dt.week().cast(pl.Utf8)).alias("semana_id"),
    ]).filter((pl.col("dia_sem") <= 5) & (pl.col("anio") >= max(2009, anio_inicio - 1))).sort("ny_dt")

    pre = (
        df.filter((pl.col("min_ny") >= 1080) | (pl.col("min_ny") <= 569))
        .group_by("dia_op", maintain_order=True)
        .agg([pl.col("open").first().alias("dia_o"), pl.col("high").max().alias("pre_h"), pl.col("low").min().alias("pre_l"), pl.col("close").last().alias("c_0929"), pl.len().alias("n_p")])
        .filter(pl.col("n_p") >= 200)
    )
    ny = (
        df.filter((pl.col("min_ny") >= 570) & (pl.col("min_ny") <= 955))
        .group_by("dia_op", maintain_order=True)
        .agg([
            pl.col("anio").first().alias("anio"), pl.col("mes").first().alias("mes"),
            pl.col("trimestre").first().alias("trimestre"), pl.col("semana_id").first().alias("semana_id"),
            pl.col("high").max().alias("ny_h"), pl.col("low").min().alias("ny_l"), pl.len().alias("n_ny"),
        ])
        .filter(pl.col("n_ny") >= 300).sort("dia_op")
        .with_columns((pl.col("ny_h") - pl.col("ny_l")).rolling_mean(window_size=14).shift(1).alias("atr_14"))
        .drop_nulls(subset=["atr_14"])
    )

    base = ny.join(pre, on="dia_op", how="inner").sort("dia_op")
    sem_ini = base.group_by("semana_id", maintain_order=True).agg(pl.col("dia_o").first().alias("sem_o"))
    mes_ini = base.group_by(["anio", "mes"], maintain_order=True).agg(pl.col("dia_o").first().alias("mes_o"))
    trim_ini = base.group_by(["anio", "trimestre"], maintain_order=True).agg(pl.col("dia_o").first().alias("trim_o"))

    base = (
        base.join(sem_ini, on="semana_id", how="left")
        .join(mes_ini, on=["anio", "mes"], how="left")
        .join(trim_ini, on=["anio", "trimestre"], how="left")
        .filter(pl.col("anio") >= anio_inicio).sort("dia_op")
    )

    df_spot = df.filter((pl.col("anio") >= anio_inicio) & (pl.col("min_ny") >= 570) & (pl.col("min_ny") <= 955)).sort("ny_dt")
    minutos_dia = {k[0]: v for k, v in df_spot.group_by("dia_op", maintain_order=True)}
    costo_spread_pts = slippage_ticks * tick
    ticks_be = slippage_ticks + math.ceil(comision_rt_usd / max(tick * valor_punto_usd, 1e-6)) + 1
    mult_sl = 0.65 if usar_relleno_fvg else 0.55
    trades = []

    for r in base.iter_rows(named=True):
        d_op = r["dia_op"]
        if d_op not in minutos_dia: continue
        atr = max(float(r["atr_14"]), 10 * tick)
        pre_h, pre_l, c_0929 = float(r["pre_h"]), float(r["pre_l"]), float(r["c_0929"])
        frac_alc = (c_0929 > float(r["sem_o"])) and (c_0929 > float(r["mes_o"])) and (c_0929 > float(r["trim_o"]))
        frac_baj = (c_0929 < float(r["sem_o"])) and (c_0929 < float(r["mes_o"])) and (c_0929 < float(r["trim_o"]))
        if not (frac_alc or frac_baj): continue

        sub = minutos_dia[d_op]
        h_a, l_a, c_a = sub["high"].to_numpy(), sub["low"].to_numpy(), sub["close"].to_numpy()
        dts_a, min_a = sub["ny_dt"].to_list(), sub["min_ny"].to_numpy()

        est_a, est_b, i_ent, dir_op, ent = 0, 0, -1, None, 0.0
        for m in range(2, len(sub) - 10):
            if min_a[m] > 690: break
            c_m = float(c_a[m])
            if frac_alc:
                if est_a == 0 and c_m > pre_h: est_a = 1
                elif est_a == 1 and c_m < pre_h: est_a = 2
                elif est_a == 2 and c_m > pre_h:
                    if not usar_relleno_fvg:
                        i_ent, dir_op, ent = m, "COMPRA", c_m; break
                    elif float(l_a[m]) > float(h_a[m - 2]):
                        niv_fvg = float(l_a[m])
                        for k in range(m + 1, min(m + 30, len(sub) - 5)):
                            if float(l_a[k]) <= niv_fvg:
                                i_ent, dir_op, ent = k, "COMPRA", niv_fvg; break
                        break
            elif frac_baj:
                if est_b == 0 and c_m < pre_l: est_b = 1
                elif est_b == 1 and c_m > pre_l: est_b = 2
                elif est_b == 2 and c_m < pre_l:
                    if not usar_relleno_fvg:
                        i_ent, dir_op, ent = m, "VENTA", c_m; break
                    elif float(h_a[m]) < float(l_a[m - 2]):
                        niv_fvg = float(h_a[m])
                        for k in range(m + 1, min(m + 30, len(sub) - 5)):
                            if float(h_a[k]) >= niv_fvg:
                                i_ent, dir_op, ent = k, "VENTA", niv_fvg; break
                        break

        if dir_op is None or i_ent >= len(sub) - 5: continue
        riesgo = mult_sl * atr
        sl_din = (ent - riesgo) if dir_op == "COMPRA" else (ent + riesgo)
        tp1 = (ent + riesgo) if dir_op == "COMPRA" else (ent - riesgo)
        tp2 = (ent + 2.0 * riesgo) if dir_op == "COMPRA" else (ent - 2.0 * riesgo)
        sl_be = (ent + ticks_be * tick) if dir_op == "COMPRA" else (ent - ticks_be * tick)

        be_on, salio, pts_b, mot = False, False, 0.0, "CIERRE_1555"
        for j in range(i_ent + 1, len(sub)):
            if dir_op == "COMPRA":
                if l_a[j] <= sl_din: pts_b, salio, mot = sl_din - ent, True, ("BE_1:1" if be_on else "SL"); break
                if not be_on and h_a[j] >= tp1: sl_din, be_on = sl_be, True
                if h_a[j] >= tp2: pts_b, salio, mot = tp2 - ent, True, "TP_1:2"; break
            else:
                if h_a[j] >= sl_din: pts_b, salio, mot = ent - sl_din, True, ("BE_1:1" if be_on else "SL"); break
                if not be_on and l_a[j] <= tp1: sl_din, be_on = sl_be, True
                if l_a[j] <= tp2: pts_b, salio, mot = ent - tp2, True, "TP_1:2"; break
        if not salio: pts_b = (float(c_a[-1]) - ent) if dir_op == "COMPRA" else (ent - float(c_a[-1]))

        pts_netos = pts_b - costo_spread_pts
        usd_neto = round(float((pts_netos * valor_punto_usd) - comision_rt_usd), 2)
        tag = "FVG" if usar_relleno_fvg else "DIRECTA"
        trades.append({
            "fecha": dts_a[i_ent].strftime("%Y-%m-%d %H:%M"),
            "tipo": f"{dir_op}_2DA_RUPT_{tag}_{mot}",
            "res": "TP" if usd_neto > 0 else "SL",
            "r": round(float(pts_netos / riesgo), 2),
            "puntos_netos": round(float(pts_netos), 2),
            "pnl_real_usd": usd_neto,
        })
    return trades


# ================= MOTOR 7C: 2DA RUPTURA + POC SESIÓN PRE-NY (SIN CVD | SL 0.75 ATR | 1:2) =================
def simular_motor7c_poc_sesion_ui(
    ruta_parquet: str,
    tick: float,
    anio_inicio: int = 2010,
    valor_punto_usd: float = 0.20,
    comision_rt_usd: float = 0.44,
    slippage_ticks: int = 2,
):
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")

    df = df.with_columns([
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.date().alias("dia_op"),
        (pl.col("ny_dt").dt.hour().cast(pl.Int32) * 60 + pl.col("ny_dt").dt.minute().cast(pl.Int32)).alias("min_ny"),
    ]).filter((pl.col("dia_op").dt.weekday() <= 5) & (pl.col("dia_op").dt.year() >= max(2009, anio_inicio - 1))).with_columns(
        pl.col("dia_op").dt.year().alias("anio")
    ).sort("ny_dt")

    pre = (
        df.filter((pl.col("min_ny") >= 1080) | (pl.col("min_ny") <= 569))
        .group_by("dia_op", maintain_order=True)
        .agg([
            pl.col("high").max().alias("pre_h"),
            pl.col("low").min().alias("pre_l"),
            pl.col("close").sort_by("volume", descending=True).first().alias("poc_pre"),
            pl.len().alias("n_p"),
        ])
        .filter(pl.col("n_p") >= 200)
    )

    ny = (
        df.filter((pl.col("min_ny") >= 570) & (pl.col("min_ny") <= 955))
        .group_by("dia_op", maintain_order=True)
        .agg([pl.col("anio").first().alias("anio"), pl.col("high").max().alias("ny_h"), pl.col("low").min().alias("ny_l"), pl.len().alias("n_ny")])
        .filter(pl.col("n_ny") >= 300).sort("dia_op")
        .with_columns((pl.col("ny_h") - pl.col("ny_l")).rolling_mean(window_size=14).shift(1).alias("atr_14"))
        .drop_nulls(subset=["atr_14"])
    )

    base = ny.join(pre, on="dia_op", how="inner").filter(pl.col("anio") >= anio_inicio).sort("dia_op")
    df_spot = df.filter((pl.col("anio") >= anio_inicio) & (pl.col("min_ny") >= 570) & (pl.col("min_ny") <= 955)).sort("ny_dt")
    minutos_dia = {k[0]: v for k, v in df_spot.group_by("dia_op", maintain_order=True)}

    costo_spread_pts = slippage_ticks * tick
    ticks_be = slippage_ticks + math.ceil(comision_rt_usd / max(tick * valor_punto_usd, 1e-6)) + 1
    trades = []

    for r in base.iter_rows(named=True):
        d_op = r["dia_op"]
        if d_op not in minutos_dia: continue
        atr = max(float(r["atr_14"]), 10 * tick)
        pre_h, pre_l, poc_s = float(r["pre_h"]), float(r["pre_l"]), float(r["poc_pre"])

        sub = minutos_dia[d_op]
        h_a, l_a, c_a = sub["high"].to_numpy(), sub["low"].to_numpy(), sub["close"].to_numpy()
        dts_a, min_a = sub["ny_dt"].to_list(), sub["min_ny"].to_numpy()

        est_a, est_b, i_ent, dir_op, ent = 0, 0, -1, None, 0.0
        for m in range(len(sub)):
            if min_a[m] > 690: break
            c_m = float(c_a[m])
            if est_a == 0 and c_m > pre_h: est_a = 1
            elif est_a == 1 and c_m < pre_h: est_a = 2
            elif est_a == 2 and c_m > pre_h and c_m > poc_s:
                i_ent, dir_op, ent = m, "COMPRA", c_m; break

            if est_b == 0 and c_m < pre_l: est_b = 1
            elif est_b == 1 and c_m > pre_l: est_b = 2
            elif est_b == 2 and c_m < pre_l and c_m < poc_s:
                i_ent, dir_op, ent = m, "VENTA", c_m; break

        if dir_op is None or i_ent >= len(sub) - 10: continue
        riesgo = 0.75 * atr
        sl_din = (ent - riesgo) if dir_op == "COMPRA" else (ent + riesgo)
        tp1 = (ent + riesgo) if dir_op == "COMPRA" else (ent - riesgo)
        tp2 = (ent + 2.0 * riesgo) if dir_op == "COMPRA" else (ent - 2.0 * riesgo)
        sl_be = (ent + ticks_be * tick) if dir_op == "COMPRA" else (ent - ticks_be * tick)

        be_on, salio, pts_b, mot = False, False, 0.0, "CIERRE_1555"
        for j in range(i_ent + 1, len(sub)):
            if dir_op == "COMPRA":
                if l_a[j] <= sl_din: pts_b, salio, mot = sl_din - ent, True, ("BE_1:1" if be_on else "SL"); break
                if not be_on and h_a[j] >= tp1: sl_din, be_on = sl_be, True
                if h_a[j] >= tp2: pts_b, salio, mot = tp2 - ent, True, "TP_1:2"; break
            else:
                if h_a[j] >= sl_din: pts_b, salio, mot = ent - sl_din, True, ("BE_1:1" if be_on else "SL"); break
                if not be_on and l_a[j] <= tp1: sl_din, be_on = sl_be, True
                if l_a[j] <= tp2: pts_b, salio, mot = ent - tp2, True, "TP_1:2"; break
        if not salio: pts_b = (float(c_a[-1]) - ent) if dir_op == "COMPRA" else (ent - float(c_a[-1]))

        pts_netos = pts_b - costo_spread_pts
        usd_neto = round(float((pts_netos * valor_punto_usd) - comision_rt_usd), 2)
        trades.append({
            "fecha": dts_a[i_ent].strftime("%Y-%m-%d %H:%M"),
            "tipo": f"{dir_op}_POC_SESION_{mot}",
            "res": "TP" if usd_neto > 0 else "SL",
            "r": round(float(pts_netos / riesgo), 2),
            "puntos_netos": round(float(pts_netos), 2),
            "pnl_real_usd": usd_neto,
        })
    return trades
