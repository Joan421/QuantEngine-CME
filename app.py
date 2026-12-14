import io
import streamlit as st
import plotly.express as px
import pandas as pd
from src.motor_backtest import cargar_datos_cme, simular_orb_15m, simular_semanal_extremo
from src.database import guardar_simulacion, obtener_historial_simulaciones

st.set_page_config(page_title="CME Quant Backtest Engine", layout="wide")
st.title("📊 Motor Cuantitativo de Backtesting — Futuros CME")
st.markdown("Arquitectura modular con **Polars**, **Streamlit** y persistencia relacional en **SQL**.")

with st.sidebar:
    st.header("Configuración del Experimento")
    activo = st.selectbox("Índice Futuro CME", ["ES (S&P 500)", "NQ (Nasdaq-100)", "YM (Dow Jones)"])
    estrategia = st.selectbox(
        "Estrategia Algorítmica",
        ["ORB 15m NY + VWAP (Alta Frecuencia)", "Reversión Máximo Semanal Anterior (ES)"]
    )
    anio_inicio = st.slider("Año inicial de evaluación", 2010, 2025, 2020)
    riesgo_usd = st.number_input("Riesgo fijo por operación ($ USD)", min_value=5, max_value=1000, value=10)
    solo_compras = st.checkbox("Filtrar solo Compras (en ORB 15m)", value=False)

mapa_archivos = {
    "ES (S&P 500)": (r"C:\Datos_Futuros\ES_1m.parquet", 0.25),
    "NQ (Nasdaq-100)": (r"C:\Datos_Futuros\NQ_1m.parquet", 0.25),
    "YM (Dow Jones)": (r"C:\Datos_Futuros\YM_1m.parquet", 1.0),
}

ruta, tick = mapa_archivos[activo]

@st.cache_data
def obtener_df(path):
    return cargar_datos_cme(path)

with st.spinner("Procesando millones de registros con Polars..."):
    df_datos = obtener_df(ruta)
    if "ORB" in estrategia:
        trades = simular_orb_15m(df_datos, tick, anio_inicio, solo_compras)
    else:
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

    # Preparar Excel nativo (.xlsx) con dos hojas limpias
    buffer_excel = io.BytesIO()
    df_resumen = pd.DataFrame([{
        "Activo": activo,
        "Estrategia": estrategia,
        "Anio_Inicio": anio_inicio,
        "Total_Operaciones": tot,
        "Ganadas_TP": ganadas,
        "Perdidas_SL": perdidas,
        "Win_Rate_Pct": round(win_rate, 2),
        "Resultado_Neto_USD": round(pnl_total, 2)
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
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    fig = px.line(
        df_res, x="fecha", y="capital_acumulado",
        title=f"Curva de Equidad Acumulada — {activo} ({estrategia})",
        labels={"fecha": "Fecha", "capital_acumulado": "Ganancia / Pérdida Neta ($ USD)"}
    )
    st.plotly_chart(fig, use_container_width=True)

    # TABLA 1: Últimas 15 operaciones directamente en pantalla
    st.subheader("📋 Registro Auditado de Últimas 15 Operaciones")
    st.dataframe(df_res.tail(15), use_container_width=True)

    # TABLA 2: Historial guardado en SQLite
    st.subheader("🗄️ Historial de Experimentos Guardados (Base de Datos SQL)")
    historial_sql = obtener_historial_simulaciones()
    if historial_sql:
        st.dataframe(pd.DataFrame(historial_sql), use_container_width=True)
    else:
        st.info("Aún no has guardado simulaciones. Haz clic en el botón de guardar para registrar este experimento en SQL.")
else:
    st.warning("No se encontraron operaciones cerradas con los filtros seleccionados.")
