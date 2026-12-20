from datetime import time
import numpy as np
import polars as pl
import os
def ruta_datos(simbolo):
    ruta_local = rf"C:\Datos_Futuros\{simbolo}_1m.parquet"
    return ruta_local if os.path.exists(ruta_local) else rf"data/{simbolo}_sample.parquet"


def obtener_trades_vwap_15m_es(ruta_es: str, anio_inicio: int = 2020):
    df = pl.read_parquet(ruta_es)
    col_t = "ts_event" if "ts_event" in df.columns else df.columns[0]
    df = df.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt")
    df = df.with_columns([
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.date().alias("dia_op"),
        (((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0) * pl.col("volume")).alias("pv"),
    ]).filter((pl.col("dia_op").dt.weekday() <= 5) & (pl.col("dia_op").dt.year() >= anio_inicio)).sort("ny_dt")

    df = df.with_columns([
        pl.col("pv").cum_sum().over("dia_op").alias("cum_pv"),
        pl.col("volume").cum_sum().over("dia_op").alias("cum_vol"),
    ]).with_columns(
        pl.when(pl.col("cum_vol") > 0).then(pl.col("cum_pv") / pl.col("cum_vol")).otherwise(pl.col("close")).alias("vwap")
    )

    df_15m = df.group_by_dynamic("ny_dt", every="15m").agg([
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").last().alias("close"),
        pl.col("vwap").last().alias("vwap"),
        pl.col("dia_op").first().alias("dia_op"),
    ]).with_columns([
        (pl.col("ny_dt") + pl.duration(hours=6)).dt.time().alias("hs"),
        (pl.col("high") - pl.col("low")).rolling_mean(window_size=20).alias("atr20"),
        (pl.col("high") - pl.col("low")).rolling_mean(window_size=100).alias("atr100"),
    ]).fill_null(strategy="backward").sort("ny_dt")

    spot = df_15m.filter((pl.col("hs") >= time(15, 30)) & (pl.col("hs") <= time(22, 0))).sort("ny_dt")
    trades = []
    r_min = 4 * 0.25

    for d_tup, g in spot.group_by("dia_op", maintain_order=True):
        if len(g) < 6:
            continue
        est, velas_rupt = 0, 0
        spot_high = float(g["high"][0])
        ent, sl, tp, dt_ent, vol_ratio = 0.0, 0.0, 0.0, None, 1.0

        for row in g.iter_rows(named=True):
            h, l, c, vwap, hs = row["high"], row["low"], row["close"], row["vwap"], row["hs"]
            if est in (0, 1):
                spot_high = max(spot_high, h)
            if est == 0:
                if hs >= time(21, 0): break
                if c > vwap and l > vwap: est = 1
            elif est == 1:
                if hs >= time(21, 0): break
                if c < vwap:
                    velas_rupt += 1
                    if velas_rupt >= 2:
                        riesgo = spot_high - c
                        if riesgo >= r_min:
                            est, ent, sl, tp = 2, c, spot_high, c - riesgo
                            dt_ent = row["ny_dt"]
                            vol_ratio = float(np.clip(row["atr100"] / max(row["atr20"], 1e-6), 0.6, 1.3))
                        else: break
                else: velas_rupt = 0
            elif est == 2:
                if h >= sl:
                    trades.append({"dt": dt_ent, "estrategia": "2_Intradia_VWAP_15m_ES", "r": -1.0, "vol_ratio": vol_ratio}); break
                if l <= tp:
                    trades.append({"dt": dt_ent, "estrategia": "2_Intradia_VWAP_15m_ES", "r": 1.0, "vol_ratio": vol_ratio}); break
    return trades

def obtener_trades_swing_nq(ruta_nq: str, anio_inicio: int = 2020):
    df = pl.read_parquet(ruta_nq)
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

    paso_bin = 5.0
    poc_sem = (
        df.with_columns(((pl.col("close") / paso_bin).round(0) * paso_bin).alias("nivel_p"))
        .group_by(["semana_op", "nivel_p"]).agg(pl.col("volume").sum().alias("vol_n"))
        .sort(["semana_op", "vol_n"], descending=[False, True])
        .group_by("semana_op", maintain_order=True).first()
        .select(["semana_op", pl.col("nivel_p").alias("poc_act")])
    )
    ext_sem = (
        df.group_by("semana_op", maintain_order=True).agg(pl.col("ny_dt").min().alias("ini"))
        .sort("ini").join(poc_sem, on="semana_op", how="left")
        .with_columns(pl.col("poc_act").shift(1).alias("prev_poc"))
    )

    df_1h = df.group_by_dynamic("ny_dt", every="1h").agg([
        pl.col("high").max().alias("high"),
        pl.col("low").min().alias("low"),
        pl.col("close").last().alias("close"),
        pl.col("vwap_sem").last().alias("vwap_sem"),
        pl.col("cvd_sem").last().alias("cvd_sem"),
        pl.col("dia_op").first().alias("dia_op"),
        pl.col("semana_op").first().alias("semana_op"),
    ]).with_columns([
        pl.col("dia_op").dt.weekday().alias("dia_sem"),
        (pl.col("high") - pl.col("low")).rolling_mean(window_size=24).alias("atr24"),
        (pl.col("high") - pl.col("low")).rolling_mean(window_size=120).alias("atr120"),
    ]).join(ext_sem.select(["semana_op", "prev_poc"]), on="semana_op", how="left").drop_nulls().sort("ny_dt")

    df_1h = df_1h.filter(pl.col("dia_op").dt.year() >= anio_inicio)
    h, l, c = df_1h["high"].to_numpy(), df_1h["low"].to_numpy(), df_1h["close"].to_numpy()
    vwap_s, cvd_s, poc = df_1h["vwap_sem"].to_numpy(), df_1h["cvd_sem"].to_numpy(), df_1h["prev_poc"].to_numpy()
    atr24, atr120 = df_1h["atr24"].to_numpy(), df_1h["atr120"].to_numpy()
    semanas, d_sem = df_1h["semana_op"].to_numpy(), df_1h["dia_sem"].to_numpy()
    dts = df_1h["ny_dt"].to_list()

    trades = []
    en_op, ent, sl, tp, dt_ent, vol_ratio = False, 0.0, 0.0, 0.0, None, 1.0
    sem_ult = None

    for i in range(4, len(df_1h)):
        if en_op:
            if l[i] <= sl:
                trades.append({"dt": dt_ent, "estrategia": "1_Swing_POC_VWAP_CVD_NQ", "r": -1.0, "vol_ratio": vol_ratio}); en_op = False
            elif h[i] >= tp:
                trades.append({"dt": dt_ent, "estrategia": "1_Swing_POC_VWAP_CVD_NQ", "r": 1.0, "vol_ratio": vol_ratio}); en_op = False
            continue

        if semanas[i] == sem_ult or d_sem[i] not in (3, 4):
            continue

        if c[i-1] <= poc[i] and c[i] > poc[i] and c[i] > vwap_s[i] and cvd_s[i] > cvd_s[i-3]:
            sl_c = min(l[i], l[i-1]) - (0.5 * atr24[i])
            riesgo = c[i] - sl_c
            if riesgo >= 2.0:
                en_op, ent, sl, tp, dt_ent = True, c[i], sl_c, c[i] + riesgo, dts[i]
                vol_ratio = float(np.clip(atr120[i] / max(atr24[i], 1e-6), 0.6, 1.3))
                sem_ult = semanas[i]
    return trades

def obtener_trades_pairs_es_nq(ruta_es: str, ruta_nq: str, anio_inicio: int = 2020):
    df_es = pl.read_parquet(ruta_es)
    col_t = "ts_event" if "ts_event" in df_es.columns else df_es.columns[0]
    es_15m = df_es.with_columns(pl.col(col_t).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt").group_by_dynamic("ny_dt", every="15m").agg(pl.col("close").last().alias("c_es"))

    df_nq = pl.read_parquet(ruta_nq)
    col_tn = "ts_event" if "ts_event" in df_nq.columns else df_nq.columns[0]
    nq_15m = df_nq.with_columns(pl.col(col_tn).dt.convert_time_zone("America/New_York").alias("ny_dt")).sort("ny_dt").group_by_dynamic("ny_dt", every="15m").agg(pl.col("close").last().alias("c_nq"))

    df_pair = es_15m.join(nq_15m, on="ny_dt", how="inner").filter(pl.col("ny_dt").dt.year() >= anio_inicio).sort("ny_dt")
    df_pair = df_pair.with_columns((pl.col("c_nq") / pl.col("c_es")).alias("ratio"))
    df_pair = df_pair.with_columns([
        pl.col("ratio").rolling_mean(window_size=40).alias("media"),
        pl.col("ratio").rolling_std(window_size=40).alias("std"),
    ]).drop_nulls().filter(pl.col("std") > 0).with_columns(
        ((pl.col("ratio") - pl.col("media")) / pl.col("std")).alias("z")
    )

    ratios, medias, zs = df_pair["ratio"].to_numpy(), df_pair["media"].to_numpy(), df_pair["z"].to_numpy()
    dts = df_pair["ny_dt"].to_list()
    trades = []
    i, n = 0, len(df_pair)

    while i < n:
        if abs(zs[i]) >= 2.0:
            r_ent, m_ent, dt_ent, es_long = ratios[i], medias[i], dts[i], zs[i] >= 2.0
            dist = abs(r_ent - m_ent)
            tp = (r_ent + dist) if es_long else (r_ent - dist)
            sl = m_ent
            for j in range(i + 1, n):
                if (es_long and ratios[j] <= sl) or (not es_long and ratios[j] >= sl):
                    trades.append({"dt": dt_ent, "estrategia": "3_Pairs_Breakout_ES_NQ", "r": -1.0, "vol_ratio": 1.0}); i = j; break
                elif (es_long and ratios[j] >= tp) or (not es_long and ratios[j] <= tp):
                    trades.append({"dt": dt_ent, "estrategia": "3_Pairs_Breakout_ES_NQ", "r": 1.0, "vol_ratio": 1.0}); i = j; break
            else: break
        i += 1
    return trades

# ================= MOTOR CENTRALIZADO DEL FONDO (RISK SCALING 2.5X) =================
print("Consolidando operaciones con Risk Scaling Institucional 2.5x (2020-2026)...")
t1 = obtener_trades_swing_nq(ruta_datos("NQ"), 2020)
t2 = obtener_trades_vwap_15m_es(ruta_datos("ES"), 2020)
t3 = obtener_trades_pairs_es_nq(ruta_datos("ES"), ruta_datos("NQ"), 2020)

todos = sorted(t1 + t2 + t3, key=lambda x: x["dt"])

capital = 100000.0
pico = capital
friccion_r = 0.03

# Presupuesto de Riesgo Escalado (2.5x sobre paridad de riesgo)
pesos_riesgo = {
    "1_Swing_POC_VWAP_CVD_NQ": 0.0300,  # 3.00% riesgo por trade
    "2_Intradia_VWAP_15m_ES": 0.0200,   # 2.00% riesgo por trade
    "3_Pairs_Breakout_ES_NQ": 0.0050,   # 0.50% riesgo por trade
}

curva = [capital]
retornos_pct = []
dia_act = None
pnl_dia_pct = 0.0
ops_ejecutadas = 0
ops_bloqueadas_riesgo = 0

stats_mesa = {
    "1_Swing_POC_VWAP_CVD_NQ": {"tp": 0, "sl": 0, "usd": 0.0},
    "2_Intradia_VWAP_15m_ES": {"tp": 0, "sl": 0, "usd": 0.0},
    "3_Pairs_Breakout_ES_NQ": {"tp": 0, "sl": 0, "usd": 0.0},
}

for tr in todos:
    dia_tr = tr["dt"].date()
    if dia_tr != dia_act:
        dia_act = dia_tr
        pnl_dia_pct = 0.0

    # Cortafuegos diario: Si el fondo pierde >= 3.5% en un día, bloquea nuevas entradas
    if pnl_dia_pct <= -0.035:
        ops_bloqueadas_riesgo += 1
        continue

    # Cortafuegos de Drawdown: Si DD > 8%, reduce exposición a la mitad (0.5x)
    dd_actual = (pico - capital) / pico
    factor_dd = 0.5 if dd_actual > 0.08 else 1.0

    mesa = tr["estrategia"]
    riesgo_base_mesa = pesos_riesgo[mesa]

    riesgo_usd = capital * riesgo_base_mesa * tr["vol_ratio"] * factor_dd
    r_neto = tr["r"] - friccion_r
    pnl_usd = riesgo_usd * r_neto

    cap_previo = capital
    capital += pnl_usd
    pico = max(pico, capital)
    ret_op = pnl_usd / cap_previo
    pnl_dia_pct += ret_op

    ops_ejecutadas += 1
    curva.append(capital)
    retornos_pct.append(ret_op)

    if tr["r"] > 0:
        stats_mesa[mesa]["tp"] += 1
    else:
        stats_mesa[mesa]["sl"] += 1
    stats_mesa[mesa]["usd"] += pnl_usd

arr_ret = np.array(retornos_pct)
arr_curva = np.array(curva)
ret_total = ((capital - 100000.0) / 100000.0) * 100.0
anios = 6.5
cagr = (((capital / 100000.0) ** (1.0 / anios)) - 1.0) * 100.0
sharpe = (np.mean(arr_ret) / np.std(arr_ret)) * np.sqrt(ops_ejecutadas / anios) if np.std(arr_ret) > 0 else 0.0
max_dd = float(np.max((np.maximum.accumulate(arr_curva) - arr_curva) / np.maximum.accumulate(arr_curva))) * 100.0
tot_tp = sum(m["tp"] for m in stats_mesa.values())
tot_sl = sum(m["sl"] for m in stats_mesa.values())
wr_global = (tot_tp / (tot_tp + tot_sl)) * 100.0

print("\n=========================================================================")
print("  PORTAFOLIO INSTITUCIONAL — RISK SCALING 2.5X (PORTABLE ALPHA 2020-2026) ")
print("=========================================================================")
print(f"  Capital Inicial:       $100,000.00 USD")
print(f"  Capital Final:         ${capital:,.2f} USD ({ret_total:+.2f}%)")
print(f"  CAGR (Anualizado):     {cagr:+.2f}% anual (vs ~4.2% Bonos del Tesoro)")
print(f"  Sharpe Ratio:          {sharpe:.2f}")
print(f"  Max Drawdown:          -{max_dd:.2f}%")
print(f"  Win Rate Global:       {wr_global:.2f}% ({tot_tp} TP / {tot_sl} SL)")
print(f"  Ops Ejecutadas:        {ops_ejecutadas} (Bloqueadas por cortafuegos: {ops_bloqueadas_riesgo})")
print("-------------------------------------------------------------------------")
print("  DESGLOSE POR MESA CUANTITATIVA:")
for k, v in stats_mesa.items():
    t_m = v["tp"] + v["sl"]
    wr_m = (v["tp"] / t_m * 100.0) if t_m > 0 else 0.0
    peso_pct = pesos_riesgo[k] * 100.0
    print(f"    - {k:<25} [Riesgo {peso_pct:.2f}%]: {v['tp']} TP / {v['sl']} SL ({wr_m:.2f}%) | Aporte: ${v['usd']:+,.2f} USD")
print("=========================================================================")
