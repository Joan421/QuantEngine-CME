def simular_pairs_trading_es_nq(ruta_es: str, ruta_nq: str, anio_inicio: int = 2020, ventana: int = 40, umbral_z: float = 2.0):
    """Simula Ruptura de Momentum Estadístico (Spread ES/NQ) a favor de la desviación con Ratio 1:1."""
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
    en_op, dir_op, fecha_ent = False, None, ""
    tp_fijo, sl_fijo = 0.0, 0.0

    for row in df_pair.iter_rows(named=True):
        ratio_act = row["ratio"]
        media_act = row["media"]
        z = row["z_score"]
        fecha_str = row["ny_dt"].strftime("%Y-%m-%d %H:%M")

        if not en_op:
            if z >= umbral_z:
                en_op = True
                dir_op = "LONG_SPREAD_BREAKOUT (Compra NQ / Venta ES)"
                fecha_ent = fecha_str
                distancia = ratio_act - media_act
                tp_fijo = ratio_act + distancia
                sl_fijo = media_act
            elif z <= -umbral_z:
                en_op = True
                dir_op = "SHORT_SPREAD_BREAKOUT (Venta NQ / Compra ES)"
                fecha_ent = fecha_str
                distancia = media_act - ratio_act
                tp_fijo = ratio_act - distancia
                sl_fijo = media_act
        else:
            if "LONG" in dir_op:
                if ratio_act <= sl_fijo:
                    trades.append({"fecha": fecha_ent, "tipo": dir_op, "res": "SL", "r": -1.0}); en_op = False
                elif ratio_act >= tp_fijo:
                    trades.append({"fecha": fecha_ent, "tipo": dir_op, "res": "TP", "r": 1.0}); en_op = False
            else:
                if ratio_act >= sl_fijo:
                    trades.append({"fecha": fecha_ent, "tipo": dir_op, "res": "SL", "r": -1.0}); en_op = False
                elif ratio_act <= tp_fijo:
                    trades.append({"fecha": fecha_ent, "tipo": dir_op, "res": "TP", "r": 1.0}); en_op = False

    return trades
