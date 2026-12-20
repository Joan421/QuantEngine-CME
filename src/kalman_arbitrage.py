import numpy as np
import polars as pl

def ejecutar_kalman_pairs_es_nq(ruta_es: str, ruta_nq: str, anio_inicio: int = 2020, umbral_z: float = 2.0, delta: float = 1e-4, vt: float = 1.0):
    """
    Arbitraje Estadístico mediante Filtro de Kalman 2D en espacio de estados:
    Estima el Hedge Ratio dinámico (Beta) e Intercepto (Alpha), congelando los parámetros
    al momento de abrir la posición para evitar sesgo de adaptación en el Take Profit / Stop Loss.
    """
    df_es = pl.read_parquet(ruta_es)
    col_t = "ts_event" if "ts_event" in df_es.columns else df_es.columns[0]
    es_15m = (
        df_es.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt"))
        .sort("ny_dt")
        .group_by_dynamic("ny_dt", every="15m")
        .agg(pl.col("close").last().alias("c_es"))
    )

    df_nq = pl.read_parquet(ruta_nq)
    col_tn = "ts_event" if "ts_event" in df_nq.columns else df_nq.columns[0]
    nq_15m = (
        df_nq.with_columns(pl.col(col_tn).dt.convert_time_zone("America/New_York").alias("ny_dt"))
        .sort("ny_dt")
        .group_by_dynamic("ny_dt", every="15m")
        .agg(pl.col("close").last().alias("c_nq"))
    )

    df_pair = (
        es_15m.join(nq_15m, on="ny_dt", how="inner")
        .filter(pl.col("ny_dt").dt.year() >= anio_inicio)
        .sort("ny_dt")
    )

    x_es = df_pair["c_es"].to_numpy()
    y_nq = df_pair["c_nq"].to_numpy()
    dts = df_pair["ny_dt"].to_list()
    n = len(df_pair)

    if n < 50:
        return []

    theta = np.zeros(2)
    P = np.zeros((2, 2))
    R = np.zeros((2, 2))
    wt = (delta / (1.0 - delta)) * np.eye(2)

    errores_e = np.zeros(n)
    std_q = np.zeros(n)
    betas = np.zeros(n)
    alphas = np.zeros(n)

    for t in range(n):
        F = np.array([x_es[t], 1.0])
        if t > 0:
            R = P + wt

        y_hat = np.dot(F, theta)
        e_t = y_nq[t] - y_hat
        Q_t = np.dot(F, np.dot(R, F)) + vt
        K_t = np.dot(R, F) / Q_t
        theta = theta + K_t * e_t
        P = R - np.outer(K_t, F).dot(R)

        errores_e[t] = e_t
        std_q[t] = np.sqrt(max(Q_t, 1e-8))
        betas[t] = theta[0]
        alphas[t] = theta[1]

    z_kalman = errores_e / std_q

    trades = []
    i = 50
    while i < n:
        if abs(z_kalman[i]) >= umbral_z:
            beta_ent = betas[i]
            alpha_ent = alphas[i]
            spread_ent = y_nq[i] - (beta_ent * x_es[i] + alpha_ent)
            dist = abs(spread_ent)
            if dist <= 0:
                i += 1
                continue

            # Ruptura de Momentum sobre Spread Congelado de Kalman (Ratio 1:1)
            es_long = z_kalman[i] >= umbral_z
            tp = (spread_ent + dist) if es_long else (spread_ent - dist)
            sl = 0.0
            dt_ent = dts[i]
            b_str = round(float(beta_ent), 3)

            for j in range(i + 1, n):
                spread_j = y_nq[j] - (beta_ent * x_es[j] + alpha_ent)
                if (es_long and spread_j <= sl) or (not es_long and spread_j >= sl):
                    trades.append({
                        "dt": dt_ent,
                        "fecha": dt_ent.strftime("%Y-%m-%d %H:%M"),
                        "estrategia": "3_Kalman_Filter_ES_NQ",
                        "tipo": f"KALMAN_{'LONG' if es_long else 'SHORT'}_BETA_{b_str}",
                        "res": "SL",
                        "r": -1.0,
                        "vol_ratio": 1.0,
                    })
                    i = j
                    break
                elif (es_long and spread_j >= tp) or (not es_long and spread_j <= tp):
                    trades.append({
                        "dt": dt_ent,
                        "fecha": dt_ent.strftime("%Y-%m-%d %H:%M"),
                        "estrategia": "3_Kalman_Filter_ES_NQ",
                        "tipo": f"KALMAN_{'LONG' if es_long else 'SHORT'}_BETA_{b_str}",
                        "res": "TP",
                        "r": 1.0,
                        "vol_ratio": 1.0,
                    })
                    i = j
                    break
            else:
                break
        i += 1

    return trades
