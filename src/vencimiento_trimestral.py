from datetime import date, timedelta
import polars as pl

def obtener_jueves_previos_vencimiento(anio_ini: int = 2010, anio_fin: int = 2026):
    jueves_cierre = []
    for anio in range(anio_ini, anio_fin + 1):
        for mes in (3, 6, 9, 12):
            primer_dia = date(anio, mes, 1)
            dias_hasta_viernes = (4 - primer_dia.weekday()) % 7
            tercer_viernes = primer_dia + timedelta(days=dias_hasta_viernes + 14)
            jueves_cierre.append(tercer_viernes - timedelta(days=1))
    return sorted(jueves_cierre)

def simular_vencimiento_trimestral_ui(ruta_parquet: str, tick: float, anio_inicio: int = 2010, nivel: str = "3_Pullback_VWAP_Semanal_Vol"):
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")

    df = df.with_columns([
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.date().alias("dia_op"),
        (((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0) * pl.col("volume")).alias("pv"),
        pl.when((pl.col("high") - pl.col("low")) > 0)
        .then(pl.col("volume") * (((pl.col("close") - pl.col("low")) - (pl.col("high") - pl.col("close"))) / (pl.col("high") - pl.col("low"))))
        .otherwise(0.0)
        .alias("delta_vol"),
    ]).filter(pl.col("dia_op").dt.weekday() <= 5).with_columns(
        (pl.col("dia_op").dt.iso_year().cast(pl.Utf8) + "_" + pl.col("dia_op").dt.week().cast(pl.Utf8)).alias("semana_op")
    ).sort("ny_dt")

    df = df.with_columns([
        pl.col("pv").cum_sum().over("semana_op").alias("cum_pv_sem"),
        pl.col("volume").cum_sum().over("semana_op").alias("cum_vol_sem"),
        pl.col("delta_vol").cum_sum().over("semana_op").alias("cvd_sem"),
    ]).with_columns(
        pl.when(pl.col("cum_vol_sem") > 0).then(pl.col("cum_pv_sem") / pl.col("cum_vol_sem")).otherwise(pl.col("close")).alias("vwap_sem")
    )

    paso_bin = tick * 20.0
    poc_sem = (
        df.with_columns(((pl.col("close") / paso_bin).round(0) * paso_bin).alias("nivel_p"))
        .group_by(["semana_op", "nivel_p"]).agg(pl.col("volume").sum().alias("vol_n"))
        .sort(["semana_op", "vol_n"], descending=[False, True])
        .group_by("semana_op", maintain_order=True).first()
        .select(["semana_op", pl.col("nivel_p").alias("poc_act")])
    )
    ext_sem = (
        df.group_by("semana_op", maintain_order=True).agg([
            pl.col("low").min().alias("sem_low"),
            pl.col("ny_dt").min().alias("ini"),
        ])
        .sort("ini").join(poc_sem, on="semana_op", how="left")
        .with_columns([
            pl.col("poc_act").shift(1).alias("prev_poc"),
            pl.col("sem_low").shift(1).alias("prev_sem_low"),
        ])
    )

    df_1h = df.group_by_dynamic("ny_dt", every="1h").agg([
        pl.col("open").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").last().alias("close"),
        pl.col("volume").sum().alias("vol"),
        pl.col("vwap_sem").last().alias("vwap_sem"),
        pl.col("cvd_sem").last().alias("cvd_sem"),
        pl.col("dia_op").first().alias("dia_op"),
        pl.col("semana_op").first().alias("semana_op"),
    ]).with_columns([
        pl.col("close").ewm_mean(span=200).alias("ema200"),
        (pl.col("high") - pl.col("low")).rolling_mean(window_size=24).alias("atr24"),
        pl.col("vol").rolling_mean(window_size=20).alias("vol_sma20"),
        pl.col("close").diff().alias("diff_c"),
    ]).with_columns([
        pl.when(pl.col("diff_c") > 0).then(pl.col("diff_c")).otherwise(0.0).ewm_mean(span=14).alias("gain"),
        pl.when(pl.col("diff_c") < 0).then(-pl.col("diff_c")).otherwise(0.0).ewm_mean(span=14).alias("loss"),
    ]).with_columns(
        (100.0 - (100.0 / (1.0 + (pl.col("gain") / pl.when(pl.col("loss") > 0).then(pl.col("loss")).otherwise(1e-8))))).alias("rsi14")
    ).join(ext_sem.select(["semana_op", "prev_poc", "prev_sem_low"]), on="semana_op", how="left").drop_nulls().sort("ny_dt")

    jueves_lista = obtener_jueves_previos_vencimiento(anio_inicio, 2026)
    trades = []

    for j_cierre in jueves_lista:
        inicio_ventana = j_cierre - timedelta(days=3)
        fin_ventana = j_cierre - timedelta(days=1)
        sub = df_1h.filter((pl.col("dia_op") >= inicio_ventana) & (pl.col("dia_op") <= j_cierre)).sort("ny_dt")
        if len(sub) < 15:
            continue

        o, l, c = sub["open"].to_numpy(), sub["low"].to_numpy(), sub["close"].to_numpy()
        vol, vol_sma = sub["vol"].to_numpy(), sub["vol_sma20"].to_numpy()
        vwap_s, cvd_s = sub["vwap_sem"].to_numpy(), sub["cvd_sem"].to_numpy()
        poc, s_low = sub["prev_poc"].to_numpy(), sub["prev_sem_low"].to_numpy()
        ema200, atr24, rsi = sub["ema200"].to_numpy(), sub["atr24"].to_numpy(), sub["rsi14"].to_numpy()
        dias, dts_ny = sub["dia_op"].to_list(), sub["ny_dt"].to_list()

        comprado, ent, sl, dt_ent = False, 0.0, 0.0, ""
        for i in range(4, len(sub)):
            d_act = dias[i]
            dt_str = dts_ny[i].strftime("%Y-%m-%d %H:%M")
            if comprado:
                if l[i] <= sl:
                    trades.append({"fecha": dt_ent, "tipo": f"VENC_{nivel}", "res": "SL", "r": -1.0})
                    break
                if d_act == j_cierre and (dts_ny[i].hour >= 16 or i == len(sub) - 1):
                    r_val = round(float((c[i] - ent) / (ent - sl)), 2)
                    trades.append({"fecha": dt_ent, "tipo": f"VENC_{nivel}", "res": "TP" if r_val > 0 else "SL", "r": r_val})
                    break
                continue
            if d_act > fin_ventana:
                break

            senal = False
            if nivel == "1_Confluencia_POC_y_CVD" and l[i] <= poc[i] and c[i] > poc[i] and cvd_s[i] > cvd_s[i-3] and c[i] > o[i]:
                senal = True
            elif nivel == "2_Rebote_EMA200_y_RSI" and l[i] <= ema200[i] and c[i] > ema200[i] and rsi[i] < 45.0 and c[i] > o[i]:
                senal = True
            elif nivel == "3_Pullback_VWAP_Semanal_Vol" and l[i] <= vwap_s[i] and c[i] > vwap_s[i] and vol[i] > 1.2 * vol_sma[i] and c[i] > o[i]:
                senal = True
            elif nivel == "4_Barrido_Minimo_Semanal_CVD" and l[i] <= s_low[i] and c[i] > s_low[i] and cvd_s[i] > cvd_s[i-3] and c[i] > o[i]:
                senal = True

            if senal:
                sl_cand = l[i] - (2.5 * atr24[i])
                if (c[i] - sl_cand) >= 8 * tick:
                    comprado, ent, sl, dt_ent = True, c[i], sl_cand, dt_str
    return trades


def simular_absorcion_panico_compras_ui(ruta_parquet: str, tick: float, anio_inicio: int = 2010):
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")
    df = df.with_columns([
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.date().alias("dia_op"),
        (((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0) * pl.col("volume")).alias("pv"),
        pl.when((pl.col("high") - pl.col("low")) > 0)
        .then(pl.col("volume") * (((pl.col("close") - pl.col("low")) - (pl.col("high") - pl.col("close"))) / (pl.col("high") - pl.col("low"))))
        .otherwise(0.0).alias("delta_vol"),
    ]).filter(pl.col("dia_op").dt.weekday() <= 5).with_columns(
        (pl.col("dia_op").dt.iso_year().cast(pl.Utf8) + "_" + pl.col("dia_op").dt.week().cast(pl.Utf8)).alias("semana_op")
    ).sort("ny_dt")

    df = df.with_columns([
        pl.col("pv").cum_sum().over("semana_op").alias("cum_pv_sem"),
        pl.col("volume").cum_sum().over("semana_op").alias("cum_vol_sem"),
        pl.col("delta_vol").cum_sum().over("semana_op").alias("cvd_sem"),
    ]).with_columns(
        pl.when(pl.col("cum_vol_sem") > 0).then(pl.col("cum_pv_sem") / pl.col("cum_vol_sem")).otherwise(pl.col("close")).alias("vwap_sem")
    )

    df_1h = df.group_by_dynamic("ny_dt", every="1h").agg([
        pl.col("open").first().alias("open"),
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").last().alias("close"),
        pl.col("volume").sum().alias("vol"),
        pl.col("vwap_sem").last().alias("vwap_sem"),
        pl.col("cvd_sem").last().alias("cvd_sem"),
        pl.col("dia_op").first().alias("dia_op"),
        pl.col("semana_op").first().alias("semana_op"),
    ]).with_columns([
        pl.col("dia_op").dt.weekday().alias("dia_sem"),
        (pl.col("high") - pl.col("low")).rolling_mean(window_size=24).alias("atr24"),
        pl.col("vol").rolling_mean(window_size=20).alias("vol_sma20"),
    ]).with_columns(
        pl.col("atr24").rolling_mean(window_size=240).alias("atr_normal")
    ).drop_nulls().filter(pl.col("dia_op").dt.year() >= anio_inicio).sort("ny_dt")

    trades = []
    for _, sub in df_1h.group_by("semana_op", maintain_order=True):
        if len(sub) < 15:
            continue
        o, l, c = sub["open"].to_numpy(), sub["low"].to_numpy(), sub["close"].to_numpy()
        vol, vol_sma = sub["vol"].to_numpy(), sub["vol_sma20"].to_numpy()
        vwap_s, cvd_s = sub["vwap_sem"].to_numpy(), sub["cvd_sem"].to_numpy()
        atr24, atr_norm = sub["atr24"].to_numpy(), sub["atr_normal"].to_numpy()
        d_sem, dts_ny = sub["dia_sem"].to_numpy(), sub["ny_dt"].to_list()
        en_op, ent, sl, dt_ent = False, 0.0, 0.0, ""
        for i in range(4, len(sub)):
            if en_op:
                if l[i] <= sl:
                    trades.append({"fecha": dt_ent, "tipo": "COMPRA_ABSORCION_PANICO_VWAP", "res": "SL", "r": -1.0})
                    break
                if d_sem[i] == 4 and (dts_ny[i].hour >= 16 or i == len(sub) - 1):
                    r_val = round(float((c[i] - ent) / (ent - sl)), 2)
                    trades.append({"fecha": dt_ent, "tipo": "COMPRA_ABSORCION_PANICO_VWAP", "res": "TP" if r_val > 0 else "SL", "r": r_val})
                    break
                continue
            if d_sem[i] in (1, 2, 3) and atr24[i] > 1.3 * atr_norm[i]:
                if l[i] <= vwap_s[i] and c[i] > vwap_s[i] and cvd_s[i] < cvd_s[i-3] and vol[i] > 1.2 * vol_sma[i] and c[i] > o[i]:
                    sl_cand = l[i] - (2.5 * atr24[i])
                    if (c[i] - sl_cand) >= 8 * tick:
                        en_op, ent, sl, dt_ent = True, c[i], sl_cand, dts_ny[i].strftime("%Y-%m-%d %H:%M")
    return trades
