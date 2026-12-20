import os
import numpy as np
from portafolio_institucional_combinado import (
    obtener_trades_swing_nq,
    obtener_trades_vwap_15m_es,
)
from src.kalman_arbitrage import ejecutar_kalman_pairs_es_nq

def ruta_datos(simbolo: str) -> str:
    ruta_local = rf"C:\Datos_Futuros\{simbolo}_1m.parquet"
    return ruta_local if os.path.exists(ruta_local) else rf"data/{simbolo}_sample.parquet"

def ejecutar_auditoria_montecarlo_y_spread(n_simulaciones: int = 1000, capital_inicial: float = 100000.0):
    print("Consolidando portafolio con Filtro de Kalman + Swing CVD + VWAP 15m...")
    t1 = obtener_trades_swing_nq(ruta_datos("NQ"), 2020)
    t2 = obtener_trades_vwap_15m_es(ruta_datos("ES"), 2020)
    t3 = ejecutar_kalman_pairs_es_nq(ruta_datos("ES"), ruta_datos("NQ"), 2020)

    todos = sorted(t1 + t2 + t3, key=lambda x: x["dt"])
    if not todos:
        print("No hay operaciones suficientes para auditar.")
        return

    pesos_riesgo = {
        "1_Swing_POC_VWAP_CVD_NQ": 0.0300,
        "2_Intradia_VWAP_15m_ES": 0.0200,
        "3_Kalman_Filter_ES_NQ": 0.0150,
    }

    # 1. Prueba de Estrés de Microestructura (Bid-Ask Spread + Comisiones)
    print("\n=== 1. PRUEBA DE ESTRÉS DE MICROESTRUCTURA (BID-ASK SPREAD + SLIPPAGE) ===")
    for nombre_esc, friccion_r in [
        ("Escenario Base Institucional (0.03R)", 0.03),
        ("Estrés Moderado Spread (0.06R)", 0.06),
        ("Estrés Extremo Alta Volatilidad (0.10R)", 0.10),
    ]:
        cap = capital_inicial
        pico = cap
        max_dd = 0.0
        for tr in todos:
            dd = (pico - cap) / pico
            factor_dd = 0.5 if dd > 0.08 else 1.0
            riesgo_usd = cap * pesos_riesgo[tr["estrategia"]] * tr["vol_ratio"] * factor_dd
            cap += riesgo_usd * (tr["r"] - friccion_r)
            pico = max(pico, cap)
            max_dd = max(max_dd, (pico - cap) / pico)
        ret_pct = ((cap - capital_inicial) / capital_inicial) * 100.0
        print(f"  {nombre_esc:<40} -> Capital Final: ${cap:,.2f} ({ret_pct:+.2f}%) | MaxDD: -{max_dd*100:.2f}%")

    # 2. Simulación de Monte Carlo (1,000 permutaciones aleatorias de secuencia de trades)
    retornos_base = np.array([
        pesos_riesgo[tr["estrategia"]] * tr["vol_ratio"] * (tr["r"] - 0.03)
        for tr in todos
    ])

    rng = np.random.default_rng(seed=42)
    capitales_finales = np.zeros(n_simulaciones)
    max_drawdowns = np.zeros(n_simulaciones)

    for s in range(n_simulaciones):
        perm = rng.permutation(retornos_base)
        curva = capital_inicial * np.cumprod(1.0 + perm)
        capitales_finales[s] = curva[-1]
        picos = np.maximum.accumulate(curva)
        max_drawdowns[s] = np.max((picos - curva) / picos) * 100.0

    # 3. Cálculo de p-valor estadístico (vs. lanzamientos aleatorios 50/50 sin ventaja)
    simulaciones_azar = np.zeros(n_simulaciones)
    magnitudes = np.abs(retornos_base)
    for s in range(n_simulaciones):
        signos_azar = rng.choice([-1.0, 1.0], size=len(magnitudes))
        ret_azar = (signos_azar * magnitudes) - (0.03 * magnitudes)
        simulaciones_azar[s] = capital_inicial * np.prod(1.0 + ret_azar)

    cap_real = capitales_finales[0]
    p_valor = float(np.mean(simulaciones_azar >= cap_real))
    prob_perdida = float(np.mean(capitales_finales < capital_inicial)) * 100.0

    print(f"\n=== 2. SIMULACIÓN DE MONTE CARLO ({n_simulaciones} ITERACIONES | VALIDACIÓN DE ROBUSTEZ) ===")
    print(f"  Mediana Capital Final (Percentil 50%):   ${np.median(capitales_finales):,.2f} USD")
    print(f"  Peor Escenario Realista (Percentil 5%):  ${np.percentile(capitales_finales, 5):,.2f} USD")
    print(f"  Mejor Escenario (Percentil 95%):         ${np.percentile(capitales_finales, 95):,.2f} USD")
    print(f"  Max Drawdown Peor Escenario (P95):       -{np.percentile(max_drawdowns, 95):.2f}%")
    print(f"  Probabilidad de Terminar en Pérdida:     {prob_perdida:.2f}%")
    print(f"  p-valor Estadístico (vs. Azar 50/50):    {p_valor:.4f} {'(ESTADÍSTICAMENTE SIGNIFICATIVO < 0.01)' if p_valor < 0.01 else ''}")

if __name__ == "__main__":
    ejecutar_auditoria_montecarlo_y_spread()
