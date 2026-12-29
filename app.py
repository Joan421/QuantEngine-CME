# ================= SECCIÓN 1 DE 3: IMPORTS Y BARRA LATERAL CON 3 MOTORES OFICIALES =================
import os
import io
import numpy as np
import streamlit as st
import plotly.express as px
import pandas as pd
from src.motor_backtest import (
    cargar_datos_cme,
    simular_orb_15m,
    simular_semanal_extremo,
    simular_ruptura_bajista_vwap_15m,
    simular_swing_poc_vwap_cvd_1h,
    simular_swing_poc_vwap_cvd_v2,
)
from src.kalman_arbitrage import ejecutar_kalman_pairs_es_nq
from src.vencimiento_trimestral import (
    simular_vencimiento_trimestral_ui,
    simular_absorcion_panico_compras_ui,
)
from src.lunes_viernes_colchon import simular_lunes_viernes_colchon_ui
from src.motores_intradia_elite import (
    simular_motor2_momentum_30m_ui,
    simular_motor3_estacional_ui,
    simular_motor4_walkforward_1m_ui,
    simular_motor5_gemelo_fractal_ui,
    simular_motor6_rango_contenido_ui,
    simular_motor7_2da_ruptura_ui,
    simular_motor7c_poc_sesion_ui,
)
from portafolio_institucional_combinado import (
    obtener_trades_swing_nq,
    obtener_trades_vwap_15m_es,
)
from src.database import guardar_simulacion, obtener_historial_simulaciones

st.set_page_config(page_title="CME Quant Backtest & Risk Engine", layout="wide")
st.title("📊 Motor Cuantitativo, E-nano NinjaTrader & Auditoría Monte Carlo — Futuros CME")
st.markdown("Arquitectura institucional con **Polars**, **Filtro de Kalman**, **Risk Parity**, **Monte Carlo** y persistencia en **SQL**.")

def ruta_datos(simbolo):
    ruta_local = rf"C:\Datos_Futuros\{simbolo}_1m.parquet"
    return ruta_local if os.path.exists(ruta_local) else rf"data/{simbolo}_sample.parquet"

mapa_archivos = {
    "NNQ / NQ (E-nano Nasdaq-100 | $0.20/pt)": (ruta_datos("NQ"), 0.25, 0.20),
    "NES / ES (E-nano S&P 500 | $0.50/pt)": (ruta_datos("ES"), 0.25, 0.50),
    "NDOW / YM (E-nano Dow Jones | $0.05/pt)": (ruta_datos("YM"), 1.0, 0.05),
}

with st.sidebar:
    st.header("Configuración del Experimento")
    estrategia = st.selectbox(
        "Modo de Simulación / Estrategia Principal",
        [
            "🥇 Motor 1 Semanal: Lunes -> Viernes E-nano (Colchón 1.5 ATR + BE)",
            "🥈 Motor 2 Intradía: Momentum Apertura 30m + Fractal + CVD (NNQ)",
            "🥉 Motor 3 Estacional: 13 Días Élite Bidireccional (09:30 -> 11:59 NY)",
            "🏅 Motor 4 Walk-Forward: Día Hábil + Sem/Trim + SL 1 ATR (1m)",
            "🧬 Motor 5 Gemelo Fractal KNN: Escaneo 09:29 NY (Dist <= 0.72 + CVD)",
            "📦 Motor 6 Rango Contenido: Asia > 0.6 ATR + Londres Inside (09:30 NY)",
            "⚡ Motor 7A 2da Ruptura Directa: Pre-NY + Fractal (SL 0.55 ATR | 1:2)",
            "🎯 Motor 7B 2da Ruptura + Relleno FVG: Pre-NY + Fractal (SL 0.65 ATR | 1:2)",
            "🔥 Motor 7C Alta Frecuencia: 2da Ruptura + POC Sesión Sin CVD (SL 0.75 ATR | 1:2)",
            "🚀 Swing 1H v2.0 Élite (Sesgo Trimestral + RSI + Ratio 1:1.5)",
            "🔥 Absorción Pánico Alta Volatilidad (Solo Compras | 63% WR)",
            "📅 Estacionalidad Vencimiento Trimestral (Triple Witching CME)",
            "🏛️ Fondo Multi-Estrategia ($100k | Kalman + Risk Parity)",
            "🎲 Auditoría Estadística Fondo (Monte Carlo 1,000 Sims + Spread)",
            "🔬 Arbitraje Estadístico — Filtro de Kalman 2D (ES / NQ)",
            "Swing 1H v1.0: POC Semanal + VWAP + CVD (70% WR)",
            "Ruptura Bajista VWAP 15m (Solo Ventas, 2 Velas)",
        ],
    )

    solo_compras, solo_mitad_semana = False, False
    nivel_vencimiento = "3_Pullback_VWAP_Semanal_Vol"
    ratio_swing_v2, filtrar_noticias_v2 = 1.5, True
    umbral_colchon, solo_noviembre, n_contratos, comision_nt, slippage_nt = 1.50, False, 1, 0.44, 2

    if "Fondo Multi-Estrategia" in estrategia:
        st.info("Portafolio descorrelacionado: Swing CVD + VWAP 15m + Filtro de Kalman 2D.")
        capital_inicial = st.number_input("Capital Inicial ($ USD)", min_value=10000, max_value=10000000, value=100000, step=10000)
        escala_riesgo = st.slider("Escalado de Riesgo (Risk Scaling)", 1.0, 3.0, 2.5, 0.5)
        anio_inicio = st.slider("Año inicial de evaluación", 2015, 2025, 2020)
    elif "Auditoría Estadística" in estrategia:
        st.info("Simulación Bootstrap de 1,000 escenarios y penalización de Bid-Ask Spread.")
        n_sims = st.slider("Iteraciones Monte Carlo", 200, 2000, 1000, 200)
        friccion_spread = st.slider("Penalización Bid-Ask Spread + Slippage (en R)", 0.03, 0.15, 0.06, 0.01)
        anio_inicio = st.slider("Año inicial de evaluación", 2015, 2025, 2020)
    elif "Kalman" in estrategia:
        activo = "ES / NQ (Kalman State-Space)"
        st.info("Hedge Ratio (Beta) dinámico congelado al entrar para evitar sesgo de adaptación.")
        umbral_z = st.slider("Umbral Z-Score de Innovación", 1.5, 3.0, 2.0, 0.25)
        anio_inicio = st.slider("Año inicial de evaluación", 2015, 2025, 2020)
        riesgo_usd = st.number_input("Riesgo fijo por operación ($ USD)", min_value=5, max_value=1000, value=10)
    else:
        activo = st.selectbox(
            "Índice Futuro E-nano CME",
            [
                "NNQ / NQ (E-nano Nasdaq-100 | $0.20/pt)",
                "NES / ES (E-nano S&P 500 | $0.50/pt)",
                "NDOW / YM (E-nano Dow Jones | $0.05/pt)",
            ],
        )
        if any(k in estrategia for k in ("Motor 1", "Motor 2", "Motor 3", "Motor 4", "Motor 5", "Motor 6", "Motor 7A", "Motor 7B", "Motor 7C")):
            st.success("Motor Oficial E-nano NinjaTrader en 1m puro con comisiones RT y Bid-Ask Spread.")
            n_contratos = st.number_input("Cantidad de Contratos E-nano", min_value=1, max_value=50, value=1)
            comision_nt = st.number_input("Comisión + Fees Ida/Vuelta ($ USD/contrato)", min_value=0.0, max_value=5.0, value=0.44, step=0.05)
            slippage_nt = st.slider("Spread + Slippage (en Ticks ida/vuelta)", 0, 6, 2)
            if "Motor 1" in estrategia:
                umbral_colchon = st.slider("Umbral Colchón Mínimo Lunes (en ATR)", 0.50, 2.50, 1.50, 0.25)
                solo_noviembre = st.checkbox("Filtrar solo Estacionalidad Élite Noviembre (PF > 2.4)", value=False)
                anio_inicio = st.slider("Año inicial de evaluación", 2010, 2025, 2020)
            elif "Motor 2" in estrategia:
                anio_inicio = st.slider("Año inicial de evaluación", 2010, 2025, 2020)
            elif "Motor 5" in estrategia:
                umbral_knn = st.slider("Umbral Máximo Similitud KNN (Distancia)", 0.40, 1.20, 0.72, 0.04)
                anio_inicio = st.slider("Año inicial de evaluación", 2015, 2026, 2026)
            else:
                anio_inicio = st.slider("Año inicial de evaluación", 2010, 2025, 2010)
            riesgo_usd = 10
        elif "v2.0 Élite" in estrategia:
            st.info("Habilita Compras o Ventas según Apertura Trimestral + EMA 200, filtra RSI (25-70) y cierra antes del vencimiento.")
            ratio_swing_v2 = st.selectbox("Ratio Riesgo/Beneficio (TP)", [1.5, 1.0, 2.0], index=0)
            filtrar_noticias_v2 = st.checkbox("Evitar semanas de NFP y CPI (Inflación)", value=True)
            anio_inicio = st.slider("Año inicial de evaluación", 2010, 2025, 2020)
            riesgo_usd = st.number_input("Riesgo fijo por operación ($ USD)", min_value=5, max_value=1000, value=10)
        elif "Vencimiento Trimestral" in estrategia:
            st.info("Compra Lun-Mié de la semana de vencimiento y cierra obligatorio el Jueves 16:00 NY (SL 2.5 ATR).")
            nivel_vencimiento = st.selectbox(
                "Nivel Institucional de Entrada",
                ["3_Pullback_VWAP_Semanal_Vol", "1_Confluencia_POC_y_CVD", "4_Barrido_Minimo_Semanal_CVD", "2_Rebote_EMA200_y_RSI"]
            )
            anio_inicio = st.slider("Año inicial de evaluación", 2010, 2025, 2010)
            riesgo_usd = st.number_input("Riesgo fijo por operación ($ USD)", min_value=5, max_value=1000, value=10)
        elif "Absorción Pánico" in estrategia:
            st.info("Compra Lun-Mié cuando hay alta volatilidad (ATR > 1.3x) + absorción en VWAP Semanal (Cierre Jueves).")
            anio_inicio = st.slider("Año inicial de evaluación", 2010, 2025, 2010)
            riesgo_usd = st.number_input("Riesgo fijo por operación ($ USD)", min_value=5, max_value=1000, value=10)
        else:
            solo_compras = st.checkbox("Filtrar solo Compras", value=("Swing" in estrategia))
            solo_mitad_semana = st.checkbox("Solo Mitad de Semana (Mié-Jue)", value=("Swing" in estrategia))
            anio_inicio = st.slider("Año inicial de evaluación", 2010, 2025, 2022 if "Swing" in estrategia else 2020)
            riesgo_usd = st.number_input("Riesgo fijo por operación ($ USD)", min_value=5, max_value=1000, value=10)

@st.cache_data
def obtener_df(path):
    return cargar_datos_cme(path)
# ================= FIN SECCIÓN 1 DE 3 =================
# ================= SECCIÓN 2 DE 3: FONDO MULTI-ESTRATEGIA Y MONTE CARLO FONDO =================
if "Fondo Multi-Estrategia" in estrategia:
    with st.spinner("Ejecutando motor institucional (Swing CVD + VWAP 15m + Filtro de Kalman)..."):
        t1 = obtener_trades_swing_nq(ruta_datos("NQ"), anio_inicio)
        t2 = obtener_trades_vwap_15m_es(ruta_datos("ES"), anio_inicio)
        t3 = ejecutar_kalman_pairs_es_nq(ruta_datos("ES"), ruta_datos("NQ"), anio_inicio)
        todos = sorted(t1 + t2 + t3, key=lambda x: x["dt"])

        capital, pico, friccion_r = float(capital_inicial), float(capital_inicial), 0.03
        factor_escala = escala_riesgo / 2.5
        pesos_riesgo = {
            "1_Swing_POC_VWAP_CVD_NQ": 0.0300 * factor_escala,
            "2_Intradia_VWAP_15m_ES": 0.0200 * factor_escala,
            "3_Kalman_Filter_ES_NQ": 0.0150 * factor_escala,
        }

        registro_fondo, retornos_pct = [], []
        dia_act, pnl_dia_pct = None, 0.0

        for tr in todos:
            dia_tr = tr["dt"].date()
            if dia_tr != dia_act:
                dia_act, pnl_dia_pct = dia_tr, 0.0
            if pnl_dia_pct <= -0.035:
                continue

            dd_actual = (pico - capital) / pico
            factor_dd = 0.5 if dd_actual > 0.08 else 1.0
            mesa = tr["estrategia"]
            pnl_usd = (capital * pesos_riesgo[mesa] * tr["vol_ratio"] * factor_dd) * (tr["r"] - friccion_r)

            cap_prev = capital
            capital += pnl_usd
            pico = max(pico, capital)
            ret_op = pnl_usd / cap_prev
            pnl_dia_pct += ret_op
            retornos_pct.append(ret_op)

            registro_fondo.append({
                "fecha": tr["dt"].strftime("%Y-%m-%d %H:%M"),
                "mesa": mesa,
                "res": "TP" if tr["r"] > 0 else "SL",
                "pnl_usd": round(pnl_usd, 2),
                "capital": round(capital, 2),
            })

    if registro_fondo:
        df_fondo = pd.DataFrame(registro_fondo)
        arr_ret, arr_cap = np.array(retornos_pct), df_fondo["capital"].to_numpy()
        anios_sim = max((pd.to_datetime(df_fondo["fecha"].iloc[-1]) - pd.to_datetime(df_fondo["fecha"].iloc[0])).days / 365.25, 0.5)
        ret_total = ((capital - capital_inicial) / capital_inicial) * 100.0
        cagr = (((capital / capital_inicial) ** (1.0 / anios_sim)) - 1.0) * 100.0
        sharpe = (np.mean(arr_ret) / np.std(arr_ret)) * np.sqrt(len(df_fondo) / anios_sim) if np.std(arr_ret) > 0 else 0.0
        max_dd = float(np.max((np.maximum.accumulate(arr_cap) - arr_cap) / np.maximum.accumulate(arr_cap))) * 100.0
        wr_global = (int((df_fondo["res"] == "TP").sum()) / len(df_fondo)) * 100.0

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Capital Final", f"${capital:,.2f}", f"{ret_total:+.2f}%")
        c2.metric("CAGR (Anual)", f"{cagr:+.2f}%")
        c3.metric("Sharpe Ratio", f"{sharpe:.2f}")
        c4.metric("Max Drawdown", f"-{max_dd:.2f}%")
        c5.metric("Win Rate Global", f"{wr_global:.2f}%", f"{len(df_fondo)} ops")

        fig_fondo = px.line(df_fondo, x="fecha", y="capital", title="Curva Institucional del Fondo Multi-Estrategia (Con Filtro de Kalman 2D)")
        st.plotly_chart(fig_fondo, use_container_width=True)

        resumen_mesas = df_fondo.groupby("mesa").agg(
            Operaciones=("res", "count"),
            Ganadas_TP=("res", lambda s: (s == "TP").sum()),
            Perdidas_SL=("res", lambda s: (s == "SL").sum()),
            Aporte_Neto_USD=("pnl_usd", "sum"),
        ).reset_index()
        resumen_mesas["Win_Rate_%"] = ((resumen_mesas["Ganadas_TP"] / resumen_mesas["Operaciones"]) * 100).round(2)
        st.dataframe(resumen_mesas, use_container_width=True)

elif "Auditoría Estadística" in estrategia:
    with st.spinner(f"Ejecutando {n_sims} simulaciones de Monte Carlo y pruebas de estrés de Bid-Ask Spread..."):
        t1 = obtener_trades_swing_nq(ruta_datos("NQ"), anio_inicio)
        t2 = obtener_trades_vwap_15m_es(ruta_datos("ES"), anio_inicio)
        t3 = ejecutar_kalman_pairs_es_nq(ruta_datos("ES"), ruta_datos("NQ"), anio_inicio)
        todos = sorted(t1 + t2 + t3, key=lambda x: x["dt"])

        pesos_riesgo = {"1_Swing_POC_VWAP_CVD_NQ": 0.0300, "2_Intradia_VWAP_15m_ES": 0.0200, "3_Kalman_Filter_ES_NQ": 0.0150}
        retornos_base = np.array([pesos_riesgo[tr["estrategia"]] * tr["vol_ratio"] * (tr["r"] - friccion_spread) for tr in todos])

        rng = np.random.default_rng(seed=42)
        cap_finales = np.zeros(n_sims)
        max_dds = np.zeros(n_sims)
        trayectorias_muestra = {}

        for s in range(n_sims):
            boot = rng.choice(retornos_base, size=len(retornos_base), replace=True)
            curva = 100000.0 * np.cumprod(1.0 + boot)
            cap_finales[s] = curva[-1]
            picos = np.maximum.accumulate(curva)
            max_dds[s] = np.max((picos - curva) / picos) * 100.0
            if s < 25:
                trayectorias_muestra[f"Sim_{s+1}"] = curva

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Mediana Capital Final (P50)", f"${np.median(cap_finales):,.2f}")
        c2.metric("Peor Escenario Realista (P5)", f"${np.percentile(cap_finales, 5):,.2f}")
        c3.metric("Max Drawdown Peor Caso (P95)", f"-{np.percentile(max_dds, 95):.2f}%")
        c4.metric("Probabilidad de Pérdida", f"{np.mean(cap_finales < 100000.0)*100:.2f}%")

        df_tray = pd.DataFrame(trayectorias_muestra)
        fig_mc = px.line(df_tray, title=f"Abanico de Trayectorias Monte Carlo Bootstrap (Fricción Spread: {friccion_spread:.2f}R)")
        fig_mc.update_layout(showlegend=False, xaxis_title="Número de Operación", yaxis_title="Capital ($ USD)")
        st.plotly_chart(fig_mc, use_container_width=True)

        fig_hist = px.histogram(cap_finales, nbins=40, title="Distribución de Capital Final tras 1,000 Escenarios Aleatorios")
        fig_hist.update_layout(showlegend=False, xaxis_title="Capital Final ($ USD)", yaxis_title="Frecuencia")
        st.plotly_chart(fig_hist, use_container_width=True)
# ================= FIN SECCIÓN 2 DE 3 =================
# ================= SECCIÓN 3 DE 3: EJECUCIÓN DE LOS 3 MOTORES OFICIALES + AUDITORÍA =================
else:
    with st.spinner("Procesando datos y auditoría institucional con Polars..."):
        if "Motor 1" in estrategia:
            ruta, tick, val_pt = mapa_archivos[activo]
            trades = simular_lunes_viernes_colchon_ui(ruta, tick, anio_inicio, umbral_colchon, val_pt, comision_nt, slippage_nt)
            if solo_noviembre:
                trades = [t for t in trades if t["fecha"][5:7] == "11"]
        elif "Motor 2" in estrategia:
            ruta, tick, val_pt = mapa_archivos[activo]
            trades = simular_motor2_momentum_30m_ui(ruta, tick, anio_inicio, val_pt, comision_nt, slippage_nt)
        elif "Motor 3" in estrategia:
            ruta, tick, val_pt = mapa_archivos[activo]
            trades = simular_motor3_estacional_ui(ruta, tick, anio_inicio, val_pt, comision_nt, slippage_nt)
        elif "Motor 4" in estrategia:
            ruta, tick, val_pt = mapa_archivos[activo]
            trades = simular_motor4_walkforward_1m_ui(ruta, tick, anio_inicio, val_pt, comision_nt, slippage_nt)
        elif "Motor 5" in estrategia:
            ruta, tick, val_pt = mapa_archivos[activo]
            trades = simular_motor5_gemelo_fractal_ui(ruta, tick, anio_inicio, umbral_knn, val_pt, comision_nt, slippage_nt)
        elif "Motor 6" in estrategia:
            ruta, tick, val_pt = mapa_archivos[activo]
            trades = simular_motor6_rango_contenido_ui(ruta, tick, anio_inicio, val_pt, comision_nt, slippage_nt)
        elif "Motor 7A" in estrategia:
            ruta, tick, val_pt = mapa_archivos[activo]
            trades = simular_motor7_2da_ruptura_ui(ruta, tick, anio_inicio, False, val_pt, comision_nt, slippage_nt)
        elif "Motor 7B" in estrategia:
            ruta, tick, val_pt = mapa_archivos[activo]
            trades = simular_motor7_2da_ruptura_ui(ruta, tick, anio_inicio, True, val_pt, comision_nt, slippage_nt)
        elif "Motor 7C" in estrategia:
            ruta, tick, val_pt = mapa_archivos[activo]
            trades = simular_motor7c_poc_sesion_ui(ruta, tick, anio_inicio, val_pt, comision_nt, slippage_nt)
        elif "v2.0 Élite" in estrategia:
            ruta, tick, _ = mapa_archivos[activo]
            trades = simular_swing_poc_vwap_cvd_v2(ruta, tick, anio_inicio, ratio_swing_v2, filtrar_noticias_v2)
        elif "Absorción Pánico" in estrategia:
            ruta, tick, _ = mapa_archivos[activo]
            trades = simular_absorcion_panico_compras_ui(ruta, tick, anio_inicio)
        elif "Vencimiento Trimestral" in estrategia:
            ruta, tick, _ = mapa_archivos[activo]
            trades = simular_vencimiento_trimestral_ui(ruta, tick, anio_inicio, nivel_vencimiento)
        elif "Kalman" in estrategia:
            trades = ejecutar_kalman_pairs_es_nq(ruta_datos("ES"), ruta_datos("NQ"), anio_inicio, umbral_z)
        elif "Swing 1H v1.0" in estrategia:
            ruta, tick, _ = mapa_archivos[activo]
            trades = simular_swing_poc_vwap_cvd_1h(ruta, tick, anio_inicio, solo_compras, solo_mitad_semana)
        else:
            ruta, tick, _ = mapa_archivos[activo]
            trades = simular_ruptura_bajista_vwap_15m(obtener_df(ruta), tick, anio_inicio)

    if trades:
        df_res = pd.DataFrame(trades)
        if "pnl_real_usd" in df_res.columns:
            df_res["pnl_usd"] = df_res["pnl_real_usd"] * n_contratos
        else:
            df_res["pnl_usd"] = df_res["r"] * riesgo_usd
        df_res["capital_acumulado"] = df_res["pnl_usd"].cumsum()

        tot = len(df_res)
        ganadas = int((df_res["res"] == "TP").sum())
        perdidas = int((df_res["res"] == "SL").sum())
        win_rate = (ganadas / tot) * 100
        pnl_total = df_res["pnl_usd"].sum()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Operaciones Cerradas", f"{tot}")
        c2.metric("TP / SL", f"{ganadas} / {perdidas}")
        c3.metric("Win Rate Neto (%)", f"{win_rate:.2f}%")
        c4.metric("Neto Real ($ USD)", f"${pnl_total:+,.2f}")

        buffer_excel = io.BytesIO()
        df_resumen = pd.DataFrame([{
            "Activo": activo, "Estrategia": estrategia, "Anio_Inicio": anio_inicio,
            "Total_Operaciones": tot, "Ganadas_TP": ganadas, "Perdidas_SL": perdidas,
            "Win_Rate_Pct": round(win_rate, 2), "Resultado_Neto_USD": round(pnl_total, 2),
        }])

        with pd.ExcelWriter(buffer_excel, engine="openpyxl") as writer:
            df_resumen.to_excel(writer, sheet_name="Resumen_Ejecutivo", index=False)
            df_res.drop(columns=["dt"], errors="ignore").to_excel(writer, sheet_name="Detalle_Operaciones", index=False)

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("💾 Guardar Experimento en Base de Datos SQL"):
                sim_id = guardar_simulacion(activo, estrategia, anio_inicio, trades, riesgo_usd)
                st.success(f"¡Experimento #{sim_id} y sus {tot} operaciones guardados en quant_cme.db!")

        with col_btn2:
            st.download_button(
                label="📥 Descargar Reporte Limpio en Excel (.xlsx)",
                data=buffer_excel.getvalue(),
                file_name=f"Reporte_{activo[:4]}_{anio_inicio}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

        fig = px.line(df_res, x="fecha", y="capital_acumulado", title=f"Curva de Equidad Neta Real (Con Comisiones y Spread) — {activo}")
        st.plotly_chart(fig, use_container_width=True)

        if any(k in estrategia for k in ("Motor 1", "Motor 2", "Motor 3", "Motor 4", "Motor 5", "Motor 6", "Motor 7A", "Motor 7B", "Motor 7C")):
            st.divider()
            st.subheader("🛡️ Auditoría Institucional Completa — Ejecución E-nano NinjaTrader (1m)")

            pnls = df_res["pnl_usd"].to_numpy()
            curva = df_res["capital_acumulado"].to_numpy()
            picos = np.maximum.accumulate(np.insert(curva, 0, 0.0))[1:]
            max_dd_usd = float(np.max(picos - curva))

            gan_arr = pnls[pnls > 0]
            per_arr = pnls[pnls <= 0]
            profit_factor = float(np.sum(gan_arr) / abs(np.sum(per_arr))) if len(per_arr) > 0 else 99.0
            anios_ev = max(2026 - anio_inicio, 1)
            sharpe_anual = float((np.mean(pnls) / np.std(pnls)) * np.sqrt(len(pnls) / anios_ev)) if np.std(pnls) > 0 else 0.0

            racha_act, max_racha = 0, 0
            for p in pnls:
                if p <= 0:
                    racha_act += 1
                    max_racha = max(max_racha, racha_act)
                else:
                    racha_act = 0

            if "Motor 1" in estrategia:
                trades_estres = simular_lunes_viernes_colchon_ui(ruta, tick, anio_inicio, umbral_colchon, val_pt, comision_nt, slippage_nt * 2)
                if solo_noviembre:
                    trades_estres = [t for t in trades_estres if t["fecha"][5:7] == "11"]
            elif "Motor 2" in estrategia:
                trades_estres = simular_motor2_momentum_30m_ui(ruta, tick, anio_inicio, val_pt, comision_nt, slippage_nt * 2)
            elif "Motor 3" in estrategia:
                trades_estres = simular_motor3_estacional_ui(ruta, tick, anio_inicio, val_pt, comision_nt, slippage_nt * 2)
            else:
                trades_estres = simular_motor4_walkforward_1m_ui(ruta, tick, anio_inicio, val_pt, comision_nt, slippage_nt * 2)
            neto_estres = sum(t["pnl_real_usd"] * n_contratos for t in trades_estres)

            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Profit Factor", f"{profit_factor:.2f}")
            a2.metric("Sharpe Anualizado", f"{sharpe_anual:.2f}")
            a3.metric("Max Drawdown ($ USD)", f"-${max_dd_usd:,.2f}", f"Racha máx SL: {max_racha}")
            a4.metric(f"Estrés Spread ({slippage_nt*2} ticks)", f"${neto_estres:+,.2f}")

            rng = np.random.default_rng(seed=42)
            n_sims_enano = 1000
            finales_mc = np.zeros(n_sims_enano)
            dds_mc = np.zeros(n_sims_enano)
            tray_mc = {}
            for s in range(n_sims_enano):
                muestra = rng.choice(pnls, size=len(pnls), replace=True)
                c_sim = np.cumsum(muestra)
                finales_mc[s] = c_sim[-1]
                p_sim = np.maximum.accumulate(np.insert(c_sim, 0, 0.0))[1:]
                dds_mc[s] = np.max(p_sim - c_sim)
                if s < 25:
                    tray_mc[f"Sim_{s+1}"] = c_sim

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Monte Carlo Mediana (P50)", f"${np.median(finales_mc):+,.2f}")
            m2.metric("Peor Escenario (P5)", f"${np.percentile(finales_mc, 5):+,.2f}")
            m3.metric("Max Drawdown Peor (P95)", f"-${np.percentile(dds_mc, 95):,.2f}")
            m4.metric("Probabilidad de Pérdida", f"{np.mean(finales_mc <= 0)*100:.2f}%")

            col_aud1, col_aud2 = st.columns(2)
            with col_aud1:
                st.markdown("**Desglose por Mecanismo de Salida**")
                df_desglose = df_res.groupby("tipo").agg(
                    Operaciones=("res", "count"),
                    Aporte_Neto_USD=("pnl_usd", "sum"),
                ).reset_index().sort_values("Aporte_Neto_USD", ascending=False)
                st.dataframe(df_desglose, use_container_width=True)

            with col_aud2:
                fig_mc_enano = px.line(pd.DataFrame(tray_mc), title="Abanico Monte Carlo (1,000 Sims E-nano)")
                fig_mc_enano.update_layout(showlegend=False, xaxis_title="Operación", yaxis_title="Capital ($ USD)", height=320)
                st.plotly_chart(fig_mc_enano, use_container_width=True)

        st.subheader("📋 Registro Auditado de Últimas 15 Operaciones")
        st.dataframe(df_res.tail(15), use_container_width=True)

        st.subheader("🗄️ Historial de Experimentos Guardados (Base de Datos SQL)")
        historial_sql = obtener_historial_simulaciones()
        if historial_sql:
            st.dataframe(pd.DataFrame(historial_sql), use_container_width=True)
    else:
        st.warning("No se encontraron operaciones cerradas con los filtros seleccionados.")
# ================= FIN SECCIÓN 3 DE 3 =================
