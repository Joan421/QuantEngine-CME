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
    simular_pairs_trading_es_nq,
    simular_ruptura_bajista_vwap_15m,
    simular_swing_poc_vwap_cvd_1h,
)
from portafolio_institucional_combinado import (
    obtener_trades_swing_nq,
    obtener_trades_vwap_15m_es,
    obtener_trades_pairs_es_nq,
)
from src.database import guardar_simulacion, obtener_historial_simulaciones

st.set_page_config(page_title="CME Quant Backtest Engine", layout="wide")
st.title("📊 Motor Cuantitativo & Fondo Multi-Estrategia — Futuros CME")
st.markdown("Arquitectura modular con **Polars**, **Paridad de Riesgo**, **Streamlit** y persistencia en **SQL**.")

def ruta_datos(simbolo):
    ruta_local = rf"C:\Datos_Futuros\{simbolo}_1m.parquet"
    return ruta_local if os.path.exists(ruta_local) else rf"data/{simbolo}_sample.parquet"

mapa_archivos = {
    "NQ (Nasdaq-100)": (ruta_datos("NQ"), 0.25),
    "ES (S&P 500)": (ruta_datos("ES"), 0.25),
    "YM (Dow Jones)": (ruta_datos("YM"), 1.0),
}

with st.sidebar:
    st.header("Configuración del Experimento")
    estrategia = st.selectbox(
        "Modo de Simulación / Estrategia",
        [
            "🏛️ Fondo Multi-Estrategia ($100k | Risk Parity 2.5x)",
            "Swing 1H: POC Semanal + VWAP + CVD (70% WR)",
            "Ruptura Bajista VWAP 15m (Solo Ventas, 2 Velas)",
            "ORB 15m NY + VWAP (Alta Frecuencia)",
            "Reversión Máximo Semanal Anterior (ES)",
            "Arbitraje Estadístico / Pairs Breakout (ES / NQ)",
        ],
    )

    if "Fondo Multi-Estrategia" in estrategia:
        st.info("Portafolio combinado de 3 mesas descorrelacionadas con Volatility Targeting y cortafuegos.")
        capital_inicial = st.number_input("Capital Inicial del Fondo ($ USD)", min_value=10000, max_value=10000000, value=100000, step=10000)
        escala_riesgo = st.slider("Escalado de Riesgo (Risk Scaling)", 1.0, 3.0, 2.5, 0.5)
        anio_inicio = st.slider("Año inicial de evaluación", 2015, 2025, 2020)
    elif "Arbitraje" in estrategia:
        activo = "ES / NQ (Spread)"
        st.info("Par correlacionado: S&P 500 (ES) vs. Nasdaq-100 (NQ)")
        ventana = st.slider("Ventana móvil (velas 15m)", 20, 120, 40)
        umbral_z = st.slider("Umbral Z-Score (Desviaciones)", 1.5, 3.5, 2.0, 0.5)
        solo_compras, solo_mitad_semana = False, False
        anio_inicio = st.slider("Año inicial de evaluación", 2010, 2025, 2020)
        riesgo_usd = st.number_input("Riesgo fijo por operación ($ USD)", min_value=5, max_value=1000, value=10)
    else:
        activo = st.selectbox("Índice Futuro CME", ["NQ (Nasdaq-100)", "ES (S&P 500)", "YM (Dow Jones)"])
        if "Swing" in estrategia:
            solo_compras = st.checkbox("Filtrar solo Compras (70.18% WR en NQ)", value=True)
            solo_mitad_semana = st.checkbox("Solo Mitad de Semana (Miércoles y Jueves)", value=True)
        elif "ORB" in estrategia:
            solo_compras = st.checkbox("Filtrar solo Compras (en ORB 15m)", value=False)
            solo_mitad_semana = False
        else:
            solo_compras, solo_mitad_semana = False, False
        anio_default = 2022 if "Swing" in estrategia else 2020
        anio_inicio = st.slider("Año inicial de evaluación", 2010, 2025, anio_default)
        riesgo_usd = st.number_input("Riesgo fijo por operación ($ USD)", min_value=5, max_value=1000, value=10)

@st.cache_data
def obtener_df(path):
    return cargar_datos_cme(path)

# ================= MODO 1: FONDO INSTITUCIONAL MULTI-ESTRATEGIA ($100K) =================
if "Fondo Multi-Estrategia" in estrategia:
    with st.spinner("Ejecutando motor institucional de Paridad de Riesgo sobre las 3 mesas..."):
        t1 = obtener_trades_swing_nq(ruta_datos("NQ"), anio_inicio)
        t2 = obtener_trades_vwap_15m_es(ruta_datos("ES"), anio_inicio)
        t3 = obtener_trades_pairs_es_nq(ruta_datos("ES"), ruta_datos("NQ"), anio_inicio)
        todos = sorted(t1 + t2 + t3, key=lambda x: x["dt"])

        capital = float(capital_inicial)
        pico = capital
        friccion_r = 0.03
        factor_escala = escala_riesgo / 2.5

        pesos_riesgo = {
            "1_Swing_POC_VWAP_CVD_NQ": 0.0300 * factor_escala,
            "2_Intradia_VWAP_15m_ES": 0.0200 * factor_escala,
            "3_Pairs_Breakout_ES_NQ": 0.0050 * factor_escala,
        }

        registro_fondo = []
        retornos_pct = []
        dia_act = None
        pnl_dia_pct = 0.0
        bloqueadas = 0

        for tr in todos:
            dia_tr = tr["dt"].date()
            if dia_tr != dia_act:
                dia_act = dia_tr
                pnl_dia_pct = 0.0

            if pnl_dia_pct <= -0.035:
                bloqueadas += 1
                continue

            dd_actual = (pico - capital) / pico
            factor_dd = 0.5 if dd_actual > 0.08 else 1.0

            mesa = tr["estrategia"]
            riesgo_usd_op = capital * pesos_riesgo[mesa] * tr["vol_ratio"] * factor_dd
            pnl_usd = riesgo_usd_op * (tr["r"] - friccion_r)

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
        arr_ret = np.array(retornos_pct)
        arr_cap = df_fondo["capital"].to_numpy()
        anios_sim = max((pd.to_datetime(df_fondo["fecha"].iloc[-1]) - pd.to_datetime(df_fondo["fecha"].iloc[0])).days / 365.25, 0.5)

        ret_total = ((capital - capital_inicial) / capital_inicial) * 100.0
        cagr = (((capital / capital_inicial) ** (1.0 / anios_sim)) - 1.0) * 100.0
        sharpe = (np.mean(arr_ret) / np.std(arr_ret)) * np.sqrt(len(df_fondo) / anios_sim) if np.std(arr_ret) > 0 else 0.0
        max_dd = float(np.max((np.maximum.accumulate(arr_cap) - arr_cap) / np.maximum.accumulate(arr_cap))) * 100.0
        tot_tp = int((df_fondo["res"] == "TP").sum())
        wr_global = (tot_tp / len(df_fondo)) * 100.0

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Capital Final", f"${capital:,.2f}", f"{ret_total:+.2f}%")
        c2.metric("CAGR (Anual)", f"{cagr:+.2f}%")
        c3.metric("Sharpe Ratio", f"{sharpe:.2f}")
        c4.metric("Max Drawdown", f"-{max_dd:.2f}%")
        c5.metric("Win Rate Global", f"{wr_global:.2f}%", f"{len(df_fondo)} ops")

        fig_fondo = px.line(
            df_fondo, x="fecha", y="capital",
            title=f"Curva Institucional del Fondo Multi-Estrategia (Capital Inicial: ${capital_inicial:,.0f} USD)",
            labels={"fecha": "Fecha", "capital": "Balance del Fondo ($ USD)"},
        )
        st.plotly_chart(fig_fondo, use_container_width=True)

        st.subheader("📊 Desglose por Mesa Cuantitativa")
        resumen_mesas = df_fondo.groupby("mesa").agg(
            Operaciones=("res", "count"),
            Ganadas_TP=("res", lambda s: (s == "TP").sum()),
            Perdidas_SL=("res", lambda s: (s == "SL").sum()),
            Aporte_Neto_USD=("pnl_usd", "sum"),
        ).reset_index()
        resumen_mesas["Win_Rate_%"] = ((resumen_mesas["Ganadas_TP"] / resumen_mesas["Operaciones"]) * 100).round(2)
        st.dataframe(resumen_mesas, use_container_width=True)

        st.subheader("📋 Últimas 15 Operaciones Ejecutadas en el Fondo")
        st.dataframe(df_fondo.tail(15), use_container_width=True)
    else:
        st.warning("No hay suficientes datos en el rango seleccionado para simular el portafolio.")

# ================= MODO 2: SIMULACIÓN INDIVIDUAL POR ESTRATEGIA =================
else:
    with st.spinner("Procesando millones de registros con Polars..."):
        if "Arbitraje" in estrategia:
            trades = simular_pairs_trading_es_nq(
                mapa_archivos["ES (S&P 500)"][0],
                mapa_archivos["NQ (Nasdaq-100)"][0],
                anio_inicio, ventana, umbral_z,
            )
        elif "Swing" in estrategia:
            ruta, tick = mapa_archivos[activo]
            trades = simular_swing_poc_vwap_cvd_1h(ruta, tick, anio_inicio, solo_compras, solo_mitad_semana)
        elif "VWAP 15m" in estrategia:
            ruta, tick = mapa_archivos[activo]
            df_datos = obtener_df(ruta)
            trades = simular_ruptura_bajista_vwap_15m(df_datos, tick, anio_inicio)
        elif "ORB" in estrategia:
            ruta, tick = mapa_archivos[activo]
            df_datos = obtener_df(ruta)
            trades = simular_orb_15m(df_datos, tick, anio_inicio, solo_compras)
        else:
            ruta, tick = mapa_archivos[activo]
            df_datos = obtener_df(ruta)
            trades = simular_semanal_extremo(df_datos, tick, anio_inicio)

    if trades:
        df_res = pd.DataFrame(trades)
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
        c3.metric("Win Rate (%)", f"{win_rate:.2f}%")
        c4.metric("Resultado Neto ($ USD)", f"${pnl_total:+,.2f}")

        buffer_excel = io.BytesIO()
        df_resumen = pd.DataFrame([{
            "Activo": activo,
            "Estrategia": estrategia,
            "Anio_Inicio": anio_inicio,
            "Total_Operaciones": tot,
            "Ganadas_TP": ganadas,
            "Perdidas_SL": perdidas,
            "Win_Rate_Pct": round(win_rate, 2),
            "Resultado_Neto_USD": round(pnl_total, 2),
        }])

        with pd.ExcelWriter(buffer_excel, engine="openpyxl") as writer:
            df_resumen.to_excel(writer, sheet_name="Resumen_Ejecutivo", index=False)
            df_res.to_excel(writer, sheet_name="Detalle_Operaciones", index=False)

        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("💾 Guardar Experimento en Base de Datos SQL"):
                nombre_est = f"{estrategia} {'(Solo Compras)' if solo_compras else ''}".strip()
                sim_id = guardar_simulacion(activo, nombre_est, anio_inicio, trades, riesgo_usd)
                st.success(f"¡Experimento #{sim_id} y sus {tot} operaciones guardados en quant_cme.db!")

        with col_btn2:
            st.download_button(
                label="📥 Descargar Reporte Limpio en Excel (.xlsx)",
                data=buffer_excel.getvalue(),
                file_name=f"Reporte_{activo[:2]}_{anio_inicio}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )

        fig = px.line(
            df_res, x="fecha", y="capital_acumulado",
            title=f"Curva de Equidad Acumulada — {activo} ({estrategia})",
            labels={"fecha": "Fecha", "capital_acumulado": "Ganancia / Pérdida Neta ($ USD)"},
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("📋 Registro Auditado de Últimas 15 Operaciones")
        st.dataframe(df_res.tail(15), use_container_width=True)

        st.subheader("🗄️ Historial de Experimentos Guardados (Base de Datos SQL)")
        historial_sql = obtener_historial_simulaciones()
        if historial_sql:
            st.dataframe(pd.DataFrame(historial_sql), use_container_width=True)
        else:
            st.info("Aún no has guardado simulaciones. Haz clic en el botón de guardar para registrar este experimento en SQL.")
    else:
        st.warning("No se encontraron operaciones cerradas con los filtros seleccionados.")

