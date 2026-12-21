import os
import numpy as np
import polars as pl
from src.lunes_viernes_colchon import simular_lunes_viernes_colchon_ui

def ruta_datos(simbolo: str) -> str:
    ruta_local = rf"C:\Datos_Futuros\{simbolo}_1m.parquet"
    return ruta_local if os.path.exists(ruta_local) else rf"data/{simbolo}_sample.parquet"

def ejecutar_auditoria_enano(simbolo: str, nombre_enano: str, tick: float, val_pt: float):
    # 1. Corrida base realista (Comisión $0.44 RT + 2 ticks spread)
    trades_base = simular_lunes_viernes_colchon_ui(
        ruta_datos(simbolo), tick, anio_inicio=2020, umbral_colchon_atr=1.50,
        valor_punto_usd=val_pt, comision_rt_usd=0.44, slippage_ticks=2
    )
    # 2. Corrida estrés extremo (Comisión $0.44 RT + 4 ticks spread)
    trades_estres = simular_lunes_viernes_colchon_ui(
        ruta_datos(simbolo), tick, anio_inicio=2020, umbral_colchon_atr=1.50,
        valor_punto_usd=val_pt, comision_rt_usd=0.44, slippage_ticks=4
    )

    df = pl.DataFrame(trades_base)
    pnls = df["pnl_real_usd"].to_numpy()
    curva = np.cumsum(pnls)
    picos = np.maximum.accumulate(np.insert(curva, 0, 0.0))[1:]
    drawdowns = picos - curva
    max_dd_usd = float(np.max(drawdowns))

    ganadoras = pnls[pnls > 0]
    perdedoras = pnls[pnls <= 0]
    win_rate = (len(ganadoras) / len(pnls)) * 100.0
    profit_factor = float(np.sum(ganadoras) / abs(np.sum(perdedoras))) if len(perdedoras) > 0 else 99.0
    sharpe_anual = float((np.mean(pnls) / np.std(pnls)) * np.sqrt(52.0)) if np.std(pnls) > 0 else 0.0

    # Racha máxima de pérdidas seguidas
    racha_act, max_racha = 0, 0
    for p in pnls:
        if p <= 0:
            racha_act += 1
            max_racha = max(max_racha, racha_act)
        else:
            racha_act = 0

    # Desglose por tipo de salida
    desglose = df.group_by("tipo").agg([
        pl.len().alias("ops"),
        pl.col("pnl_real_usd").sum().alias("neto_usd")
    ]).sort("neto_usd", descending=True)

    # Monte Carlo Bootstrap (1,000 simulaciones)
    rng = np.random.default_rng(seed=42)
    n_sims = 1000
    finales_mc = np.zeros(n_sims)
    dds_mc = np.zeros(n_sims)
    for s in range(n_sims):
        muestra = rng.choice(pnls, size=len(pnls), replace=True)
        c_sim = np.cumsum(muestra)
        finales_mc[s] = c_sim[-1]
        p_sim = np.maximum.accumulate(np.insert(c_sim, 0, 0.0))[1:]
        dds_mc[s] = np.max(p_sim - c_sim)

    neto_estres = sum(t["pnl_real_usd"] for t in trades_estres)

    print(f"\n==========================================================================================")
    print(f"  AUDITORÍA INSTITUCIONAL — {nombre_enano} (1 CONTRATO E-NANO NINJATRADER | 2020–2026)")
    print(f"==========================================================================================")
    print(f"  1. RENDIMIENTO Y RIESGO REAL (Comisión $0.44 + 2 Ticks Spread):")
    print(f"     * Operaciones Totales : {len(pnls)} semanas | Win Rate Neto: {win_rate:.2f}% ({len(ganadoras)} TP / {len(perdedoras)} SL)")
    print(f"     * Beneficio Neto Real : ${np.sum(pnls):+,.2f} USD | Profit Factor: {profit_factor:.2f} | Sharpe: {sharpe_anual:.2f}")
    print(f"     * Max Drawdown ($)    : -${max_dd_usd:,.2f} USD | Peor Semana: ${np.min(pnls):+,.2f} USD | Racha Máx SL: {max_racha}")
    print(f"\n  2. DESGLOSE POR MECANISMO DE SALIDA:")
    for row in desglose.iter_rows(named=True):
        print(f"     * {row['tipo']:<26}: {row['ops']:>3} ops | Aporte Neto: ${row['neto_usd']:+9,.2f} USD")
    print(f"\n  3. SIMULACIÓN DE MONTE CARLO (1,000 ESCENARIOS ALEATORIOS):")
    print(f"     * Mediana Ganancia (P50)   : ${np.median(finales_mc):+,.2f} USD")
    print(f"     * Peor Escenario (P5)      : ${np.percentile(finales_mc, 5):+,.2f} USD")
    print(f"     * Max Drawdown Peor (P95)  : -${np.percentile(dds_mc, 95):,.2f} USD")
    print(f"     * Probabilidad de Pérdida  : {np.mean(finales_mc <= 0)*100:.2f}%")
    print(f"\n  4. PRUEBA DE ESTRÉS EXTREMO (4 Ticks de Spread / Slippage):")
    print(f"     * Beneficio Neto bajo Estrés: ${neto_estres:+,.2f} USD")

if __name__ == "__main__":
    for sym, nom, tk, vp in [
        ("NQ", "NNQ (E-nano Nasdaq-100 | $0.20/pt)", 0.25, 0.20),
        ("ES", "NES (E-nano S&P 500 | $0.50/pt)", 0.25, 0.50),
        ("YM", "NDOW (E-nano Dow Jones | $0.05/pt)", 1.0, 0.05),
    ]:
        ejecutar_auditoria_enano(sym, nom, tk, vp)
