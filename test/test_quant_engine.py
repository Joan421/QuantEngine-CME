import os
import pytest
from src.kalman_arbitrage import ejecutar_kalman_pairs_es_nq
from src.motor_backtest import cargar_datos_cme, simular_ruptura_bajista_vwap_15m, simular_swing_poc_vwap_cvd_1h
from src.database import guardar_simulacion, obtener_historial_simulaciones

RUTA_ES = "data/ES_sample.parquet"
RUTA_NQ = "data/NQ_sample.parquet"

def test_archivos_muestra_existen():
    assert os.path.exists(RUTA_ES), "Falta data/ES_sample.parquet"
    assert os.path.exists(RUTA_NQ), "Falta data/NQ_sample.parquet"

def test_filtro_kalman_sin_sesgo_adaptacion():
    trades = ejecutar_kalman_pairs_es_nq(RUTA_ES, RUTA_NQ, anio_inicio=2025)
    assert isinstance(trades, list)
    if len(trades) > 0:
        resultados = {t["res"] for t in trades}
        assert resultados.issubset({"TP", "SL"})
        assert all(t["r"] in (1.0, -1.0) for t in trades)

def test_estrategia_vwap_15m_estructura():
    df_es = cargar_datos_cme(RUTA_ES)
    trades = simular_ruptura_bajista_vwap_15m(df_es, tick=0.25, anio_inicio=2025)
    assert isinstance(trades, list)
    for tr in trades:
        assert tr["tipo"] == "VENTA_VWAP_15M"
        assert tr["r"] in (1.0, -1.0)

def test_estrategia_swing_poc_cvd_estructura():
    trades = simular_swing_poc_vwap_cvd_1h(RUTA_NQ, tick=0.25, anio_inicio=2025)
    assert isinstance(trades, list)
    for tr in trades:
        assert "SWING_POC_VWAP_CVD" in tr["tipo"]
        assert tr["r"] in (1.0, -1.0)

def test_persistencia_sql_auditoria():
    trades_mock = [{"fecha": "2026-01-15 10:00", "tipo": "TEST_UNITARIO", "res": "TP", "r": 1.0}]
    sim_id = guardar_simulacion("ES_TEST", "Suite Pytest", 2026, trades_mock, riesgo_usd=10.0)
    assert sim_id is not None
    historial = obtener_historial_simulaciones()
    assert len(historial) >= 1
