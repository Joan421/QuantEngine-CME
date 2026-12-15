from datetime import time
import polars as pl
from src.indicadores import agregar_vwap_diario

def cargar_datos_cme(ruta_parquet: str) -> pl.DataFrame:
    df = pl.read_parquet(ruta_parquet)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns([
        pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt"),
        pl.col(col_t).dt.convert_time_zone("America/Bogota").alias("col_dt"),
    ]).sort("ny_dt")

    df = df.with_columns([
        (pl.col("ny_dt") + pl.duration(hours=6)).alias("dt_s"),
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.date().alias("dia_op"),
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.time().alias("hs"),
    ]).filter(pl.col("dia_op").dt.weekday() <= 5).sort("ny_dt")

    return agregar_vwap_diario(df)

def simular_orb_15m(df: pl.DataFrame, tick: float, anio_inicio: int = 2020, solo_compras: bool = False):
    """Simula estrategia Opening Range Breakout (09:30-09:44 NY) filtrada por VWAP (1:1)."""
    df_f = df.filter(pl.col("dia_op").dt.year() >= anio_inicio)

    orb = df_f.filter((pl.col("hs") >= time(15, 30)) & (pl.col("hs") < time(15, 45))).group_by("dia_op").agg([
        pl.col("high").max().alias("orb_h"),
        pl.col("low").min().alias("orb_l"),
        pl.len().alias("n_orb"),
    ]).filter(pl.col("n_orb") >= 10)

    sesion = df_f.filter((pl.col("hs") >= time(15, 45)) & (pl.col("hs") <= time(22, 0))).sort("ny_dt")
    datos = sesion.join(orb, on="dia_op", how="inner").sort("ny_dt")

    trades = []
    d_min = 4 * tick

    for d_tup, g in datos.group_by("dia_op", maintain_order=True):
        dia = d_tup[0] if isinstance(d_tup, tuple) else d_tup
        oh, ol = float(g["orb_h"][0]), float(g["orb_l"][0])
        if (oh - ol) < d_min:
            continue

        en_op, dir_op, ent, sl, tp = False, None, 0.0, 0.0, 0.0
        for row in g.iter_rows(named=True):
            h, l, c, vwap, hs = row["high"], row["low"], row["close"], row["vwap"], row["hs"]
            if not en_op:
                if hs >= time(17, 30):
                    break
                if c > oh and c > vwap:
                    en_op, dir_op, ent, sl = True, "COMPRA", c, ol
                    tp = ent + (ent - sl)
                elif not solo_compras and c < ol and c < vwap:
                    en_op, dir_op, ent, sl = True, "VENTA", c, oh
                    tp = ent - (sl - ent)
            else:
                if dir_op == "COMPRA":
                    if l <= sl: trades.append({"fecha": str(dia), "tipo": dir_op, "res": "SL", "r": -1.0}); break
                    if h >= tp: trades.append({"fecha": str(dia), "tipo": dir_op, "res": "TP", "r": 1.0}); break
                else:
                    if h >= sl: trades.append({"fecha": str(dia), "tipo": dir_op, "res": "SL", "r": -1.0}); break
                    if l <= tp: trades.append({"fecha": str(dia), "tipo": dir_op, "res": "TP", "r": 1.0}); break
    return trades

def simular_semanal_extremo(df: pl.DataFrame, tick: float, anio_inicio: int = 2020):
    """Simula reversión al tocar extremo de la semana anterior hacia extremo actual (1:1)."""
    df_s = df.with_columns(
        (pl.col("dt_s").dt.iso_year() * 100 + pl.col("dt_s").dt.week()).alias("sem_id")
    )
    semanas = df_s.group_by("sem_id", maintain_order=True).agg([
        pl.col("high").max().alias("sh"),
        pl.col("low").min().alias("sl"),
        pl.len().alias("n"),
    ]).filter(pl.col("n") >= 500)

    mapa_prev, prev_val = {}, None
    for row in semanas.iter_rows(named=True):
        if prev_val is not None:
            mapa_prev[row["sem_id"]] = prev_val
        prev_val = (float(row["sh"]), float(row["sl"]))

    trades = []
    d_min = 4 * tick

    for s_tup, g in df_s.group_by("sem_id", maintain_order=True):
        sem = s_tup[0] if isinstance(s_tup, tuple) else s_tup
        if sem not in mapa_prev or len(g) < 500:
            continue
        anio = g["dt_s"][0].year
        if anio < anio_inicio:
            continue

        prev_h, _ = mapa_prev[sem]
        highs, lows = g["high"].to_numpy(), g["low"].to_numpy()
        fecha_sem = str(g["dia_op"][0])
        c_low, en_op, tp, sl = lows[0], False, 0.0, 0.0

        for h, l in zip(highs, lows):
            if not en_op:
                c_low = min(c_low, l)
                if h >= prev_h:
                    dist = prev_h - c_low
                    if dist >= d_min:
                        en_op, tp, sl = True, c_low, prev_h + dist
                    else:
                        break
            else:
                if h >= sl: trades.append({"fecha": fecha_sem, "tipo": "VENTA", "res": "SL", "r": -1.0}); break
                if l <= tp: trades.append({"fecha": fecha_sem, "tipo": "VENTA", "res": "TP", "r": 1.0}); break
    return trades

def simular_pairs_trading_es_nq(ruta_es: str, ruta_nq: str, anio_inicio: int = 2020, ventana: int = 40, umbral_z: float = 2.0):
    """Simula Ruptura de Momentum Estadístico (Spread ES/NQ) en velas de 15m con Ratio 1:1."""
    df_es = pl.read_parquet(ruta_es)
    col_t = "ts_event" if "ts_event" in df_es.columns else df_es.columns[0]
    df_es = df_es.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")
    es_15m = df_es.group_by_dynamic("ny_dt", every="15m").agg(pl.col("close").last().alias("c_es"))

    df_nq = pl.read_parquet(ruta_nq)
    col_tn = "ts_event" if "ts_event" in df_nq.columns else df_nq.columns[0]
    df_nq = df_nq.with_columns(pl.col(col_tn).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")
    nq_15m = df_nq.group_by_dynamic("ny_dt", every="15m").agg(pl.col("close").last().alias("c_nq"))

    df_pair = es_15m.join(nq_15m, on="ny_dt", how="inner").filter(pl.col("ny_dt").dt.year() >= anio_inicio).sort("ny_dt")
    df_pair = df_pair.with_columns((pl.col("c_nq") / pl.col("c_es")).alias("ratio"))
    df_pair = df_pair.with_columns([
        pl.col("ratio").rolling_mean(window_size=ventana).alias("media"),
        pl.col("ratio").rolling_std(window_size=ventana).alias("std"),
    ]).drop_nulls().filter(pl.col("std") > 0).with_columns(
        ((pl.col("ratio") - pl.col("media")) / pl.col("std")).alias("z_score")
    )

    ratios = df_pair["ratio"].to_numpy()
    medias = df_pair["media"].to_numpy()
    zs = df_pair["z_score"].to_numpy()
    fechas = [dt.strftime("%Y-%m-%d %H:%M") for dt in df_pair["ny_dt"].to_list()]

    trades = []
    i = 0
    n = len(df_pair)

    while i < n:
        z = zs[i]
        if z >= umbral_z or z <= -umbral_z:
            ratio_ent = ratios[i]
            media_ent = medias[i]
            fecha_ent = fechas[i]
            es_long = z >= umbral_z
            dir_op = "LONG_SPREAD_BREAKOUT (Compra NQ / Venta ES)" if es_long else "SHORT_SPREAD_BREAKOUT (Venta NQ / Compra ES)"
            dist = abs(ratio_ent - media_ent)

            tp_fijo = (ratio_ent + dist) if es_long else (ratio_ent - dist)
            sl_fijo = media_ent

            for j in range(i + 1, n):
                r_act = ratios[j]
                if es_long:
                    if r_act <= sl_fijo:
                        trades.append({"fecha": fecha_ent, "tipo": dir_op, "res": "SL", "r": -1.0})
                        i = j
                        break
                    elif r_act >= tp_fijo:
                        trades.append({"fecha": fecha_ent, "tipo": dir_op, "res": "TP", "r": 1.0})
                        i = j
                        break
                else:
                    if r_act >= sl_fijo:
                        trades.append({"fecha": fecha_ent, "tipo": dir_op, "res": "SL", "r": -1.0})
                        i = j
                        break
                    elif r_act <= tp_fijo:
                        trades.append({"fecha": fecha_ent, "tipo": dir_op, "res": "TP", "r": 1.0})
                        i = j
                        break
            else:
                break
        i += 1

    return trades

def simular_ruptura_bajista_vwap_15m(df: pl.DataFrame, tick: float, anio_inicio: int = 2020):
    """Simula ruptura bajista de VWAP en 15m (Solo Ventas, mín 2 velas bajo VWAP, SL Máximo Spot, 1:1)."""
    df_f = df.filter(pl.col("dia_op").dt.year() >= anio_inicio)
    df_15m = df_f.group_by_dynamic("ny_dt", every="15m").agg([
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").last().alias("close"),
        pl.col("vwap").last().alias("vwap"),
        pl.col("dia_op").first().alias("dia_op"),
    ]).with_columns(
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.time().alias("hs")
    ).sort("ny_dt")

    spot = df_15m.filter((pl.col("hs") >= time(15, 30)) & (pl.col("hs") <= time(22, 0))).sort("ny_dt")
    trades = []
    r_min = 4 * tick

    for d_tup, g in spot.group_by("dia_op", maintain_order=True):
        dia = d_tup[0] if isinstance(d_tup, tuple) else d_tup
        if len(g) < 6:
            continue

        est, velas_rupt = 0, 0
        spot_high = float(g["high"][0])
        ent, sl, tp = 0.0, 0.0, 0.0

        for row in g.iter_rows(named=True):
            h, l, c, vwap, hs = row["high"], row["low"], row["close"], row["vwap"], row["hs"]
            if est in (0, 1):
                spot_high = max(spot_high, h)

            if est == 0:
                if hs >= time(21, 0):
                    break
                if c > vwap and l > vwap:
                    est = 1
            elif est == 1:
                if hs >= time(21, 0):
                    break
                if c < vwap:
                    velas_rupt += 1
                    if velas_rupt >= 2:
                        riesgo = spot_high - c
                        if riesgo >= r_min:
                            est, ent, sl = 2, c, spot_high
                            tp = ent - riesgo
                        else:
                            break
                else:
                    velas_rupt = 0
            elif est == 2:
                if h >= sl:
                    trades.append({"fecha": str(dia), "tipo": "VENTA_VWAP_15M", "res": "SL", "r": -1.0}); break
                if l <= tp:
                    trades.append({"fecha": str(dia), "tipo": "VENTA_VWAP_15M", "res": "TP", "r": 1.0}); break
    return trades

