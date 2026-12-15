from fastapi import FastAPI, Query, HTTPException
from src.motor_backtest import (
    cargar_datos_cme,
    simular_orb_15m,
    simular_semanal_extremo,
    simular_pairs_trading_es_nq,
    simular_ruptura_bajista_vwap_15m,
)
from src.database import obtener_historial_simulaciones

app = FastAPI(
    title="CME Quant Backtest API",
    description="API REST para simulación cuantitativa, arbitraje estadístico y auditoría SQL.",
    version="1.2.0"
)

import os

def ruta_datos(simbolo):
    ruta_local = rf"C:\Datos_Futuros\{simbolo}_1m.parquet"
    return ruta_local if os.path.exists(ruta_local) else rf"data/{simbolo}_sample.parquet"

MAPA_ACTIVOS = {
    "ES": (ruta_datos("ES"), 0.25),
    "NQ": (ruta_datos("NQ"), 0.25),
    "YM": (ruta_datos("YM"), 1.0),
}


@app.get("/")
def estado_api():
    return {"estado": "online", "servicio": "CME Quant Backtest API", "version": "1.2.0"}

@app.get("/simular")
def ejecutar_simulacion(
    activo: str = Query("ES", description="Índice CME: ES, NQ o YM"),
    estrategia: str = Query("VWAP_15M", description="Estrategia: VWAP_15M, ORB o SEMANAL"),
    anio_inicio: int = Query(2020, ge=2010, le=2026),
    riesgo_usd: float = Query(10.0, gt=0),
    solo_compras: bool = Query(False)
):
    activo_up = activo.upper()
    if activo_up not in MAPA_ACTIVOS:
        raise HTTPException(status_code=400, detail="Activo inválido. Usa ES, NQ o YM.")

    ruta, tick = MAPA_ACTIVOS[activo_up]
    df = cargar_datos_cme(ruta)
    est_up = estrategia.upper()

    if est_up == "VWAP_15M":
        trades = simular_ruptura_bajista_vwap_15m(df, tick, anio_inicio)
    elif est_up == "ORB":
        trades = simular_orb_15m(df, tick, anio_inicio, solo_compras)
    elif est_up == "SEMANAL":
        trades = simular_semanal_extremo(df, tick, anio_inicio)
    else:
        raise HTTPException(status_code=400, detail="Estrategia inválida. Usa VWAP_15M, ORB o SEMANAL.")

    tot = len(trades)
    ganadas = sum(1 for t in trades if t["res"] == "TP")
    perdidas = sum(1 for t in trades if t["res"] == "SL")
    win_rate = round((ganadas / tot) * 100, 2) if tot > 0 else 0.0
    pnl_neto = round(sum(t["r"] * riesgo_usd for t in trades), 2)

    return {
        "parametros": {"activo": activo_up, "estrategia": est_up, "anio_inicio": anio_inicio},
        "metricas": {"total_operaciones": tot, "ganadas_tp": ganadas, "perdidas_sl": perdidas, "win_rate_pct": win_rate, "resultado_neto_usd": pnl_neto},
        "ultimas_5_operaciones": trades[-5:]
    }

@app.get("/pairs-trading")
def ejecutar_pairs_trading(
    anio_inicio: int = Query(2020, ge=2010, le=2026),
    ventana: int = Query(40, ge=10, le=200, description="Velas de 15m para media móvil"),
    umbral_z: float = Query(2.0, gt=0.5, le=4.0, description="Desviaciones estándar de entrada"),
    riesgo_usd: float = Query(10.0, gt=0)
):
    trades = simular_pairs_trading_es_nq(
        MAPA_ACTIVOS["ES"][0], MAPA_ACTIVOS["NQ"][0], anio_inicio, ventana, umbral_z
    )
    tot = len(trades)
    ganadas = sum(1 for t in trades if t["res"] == "TP")
    perdidas = sum(1 for t in trades if t["res"] == "SL")
    win_rate = round((ganadas / tot) * 100, 2) if tot > 0 else 0.0
    pnl_neto = round(sum(t["r"] * riesgo_usd for t in trades), 2)

    return {
        "modelo": "Pairs Breakout Institucional (ES / NQ)",
        "parametros": {"anio_inicio": anio_inicio, "ventana_15m": ventana, "umbral_z_score": umbral_z},
        "metricas": {"total_operaciones": tot, "ganadas_tp": ganadas, "perdidas_sl": perdidas, "win_rate_pct": win_rate, "resultado_neto_usd": pnl_neto},
        "ultimas_5_operaciones": trades[-5:]
    }

@app.get("/historial-sql")
def consultar_historial():
    return {"historial": obtener_historial_simulaciones()}
