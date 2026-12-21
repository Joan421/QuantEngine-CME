# ================= SECCIÓN 1: PREPARACIÓN DE DATOS A 1 MINUTO (1M) =================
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
        pl.col("ny_dt").dt.hour().alias("hora_ny"),
    ]).sort("ny_dt")

    # Calcular ATR de 24 horas en resolución de 1h y unirlo a cada minuto sin look-ahead bias (shift 1h)
    df_atr = (
        df.group_by_dynamic("ny_dt", every="1h")
        .agg([
            pl.col("high").max().alias("h_1h"),
            pl.col("low").min().alias("l_1h"),
        ])
        .with_columns((pl.col("h_1h") - pl.col("l_1h")).rolling_mean(window_size=24).shift(1).alias("atr24"))
        .select(["ny_dt", "atr24"])
    )

    df_1m = df.join_asof(df_atr, on="ny_dt", strategy="backward").drop_nulls(subset=["atr24"]).sort("ny_dt")
# ================= FIN SECCIÓN 1 =================
# ================= SECCIÓN 2: EJECUCIÓN CRONOLÓGICA MINUTO A MINUTO =================
    jueves_trim = obtener_jueves_trimestrales(anio_inicio, 2027)
    costo_spread_pts = slippage_ticks * tick
    valor_tick_usd = max(tick * valor_punto_usd, 1e-6)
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

    for _, sub in df_1m.group_by("semana_op", maintain_order=True):
        if len(sub) < 1500:
            continue

        o = sub["open"].to_numpy()
        h = sub["high"].to_numpy()
        l = sub["low"].to_numpy()
        c = sub["close"].to_numpy()
        atr24 = sub["atr24"].to_numpy()
        d_sem = sub["dia_sem"].to_numpy()
        horas = sub["hora_ny"].to_numpy()
        dias = sub["dia_op"].to_list()
        dts = sub["ny_dt"].to_list()

        if d_sem[0] != 1 or d_sem[-1] != 5:
            continue

        # Localizar el último minuto del lunes (donde dia_sem pasa de 1 a > 1)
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

        # 1. Evaluación al cierre exacto del último minuto del lunes
        if (cierre_l - min_l) / atr_l < umbral_colchon_atr:
            registrar_trade(dt_ent, "LUN_VIE_SALIDA_LUNES", cierre_l - ent, atr_l)
            continue

        # 2. Ejecución minuto a minuto desde el primer minuto del martes hasta el cierre del viernes
        sl_actual = min_l - tick
        be_activado = False
        salio = False

        for i in range(idx_fin_lunes + 1, len(sub)):
            # Primero verificamos si este minuto tocó el SL vigente
            if l[i] <= sl_actual:
                etq = "LUN_VIE_BREAKEVEN_PROFIT" if be_activado else "LUN_VIE_SL_MIN_LUNES"
                registrar_trade(dt_ent, etq, sl_actual - ent, atr_l)
                salio = True
                break

            # Después verificamos si este minuto alcanzó +1.5 ATR para proteger a partir del minuto siguiente
            if not be_activado and (h[i] - ent) >= (1.5 * atr_l):
                sl_actual = ent + (ticks_be_positivo * tick)
                be_activado = True

            # Cierre obligatorio el jueves 16:00 NY en semana de vencimiento trimestral
            if dias[i] in jueves_trim and horas[i] >= 16:
                registrar_trade(dt_ent, "LUN_VIE_CIERRE_TRIM", float(c[i]) - ent, atr_l)
                salio = True
                break

        if not salio:
            registrar_trade(dt_ent, "LUN_VIE_CIERRE_VIERNES", float(c[-1]) - ent, atr_l)

    return trades
# ================= FIN SECCIÓN 2 =================
