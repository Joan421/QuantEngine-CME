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
    """Simula Ruptura de Momentum Estadístico (Spread ES/NQ) evaluando todas las señales sin bloqueo."""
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

        trades = []
    posiciones_abiertas = []
    z_anterior = 0.0

    for row in df_pair.iter_rows(named=True):
        ratio_act = row["ratio"]
        media_act = row["media"]
        z = row["z_score"]
        fecha_str = row["ny_dt"].strftime("%Y-%m-%d %H:%M")

        # 1. Revisar posiciones abiertas
        siguen_abiertas = []
        for pos in posiciones_abiertas:
            if pos["lado"] == "LONG":
                if ratio_act <= pos["sl"]:
                    trades.append({"fecha": pos["fecha"], "tipo": pos["tipo"], "res": "SL", "r": -1.0})
                elif ratio_act >= pos["tp"]:
                    trades.append({"fecha": pos["fecha"], "tipo": pos["tipo"], "res": "TP", "r": 1.0})
                else:
                    siguen_abiertas.append(pos)
            else:
                if ratio_act >= pos["sl"]:
                    trades.append({"fecha": pos["fecha"], "tipo": pos["tipo"], "res": "SL", "r": -1.0})
                elif ratio_act <= pos["tp"]:
                    trades.append({"fecha": pos["fecha"], "tipo": pos["tipo"], "res": "TP", "r": 1.0})
                else:
                    siguen_abiertas.append(pos)
        posiciones_abiertas = siguen_abiertas

        # 2. Entrar SOLO en el cruce exacto del umbral (evita entradas tardías en velas consecutivas)
        if z >= umbral_z and z_anterior < umbral_z:
            distancia = ratio_act - media_act
            posiciones_abiertas.append({
                "lado": "LONG",
                "fecha": fecha_str,
                "tipo": "LONG_SPREAD_BREAKOUT (Compra NQ / Venta ES)",
                "tp": ratio_act + distancia,
                "sl": media_act
            })
        elif z <= -umbral_z and z_anterior > -umbral_z:
            distancia = media_act - ratio_act
            posiciones_abiertas.append({
                "lado": "SHORT",
                "fecha": fecha_str,
                "tipo": "SHORT_SPREAD_BREAKOUT (Venta NQ / Compra ES)",
                "tp": ratio_act - distancia,
                "sl": media_act
            })

        z_anterior = z

    return trades
