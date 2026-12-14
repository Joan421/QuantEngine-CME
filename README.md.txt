# 📊 CME Quant Backtest Engine

Motor modular de análisis cuantitativo y simulación algorítmica (*backtesting*) desarrollado en **Python** para evaluar estrategias intradía y semanales sobre futuros de índices americanos (**ES**, **NQ**, **YM**) del mercado CME Globex.

## 🚀 Arquitectura y Tecnologías
* **Lenguaje:** Python 3.14
* **Procesamiento de Datos:** Polars & NumPy (procesamiento columnar de +16 años de series temporales minuto a minuto en formato Apache Parquet).
* **Visualización e Interfaz Web:** Streamlit & Plotly.
* **Ingesta de Datos:** API Histórica de Databento (`GLBX.MDP3`).

## 📂 Estructura del Proyecto
```text
QuantEngine_CME/
├── app.py                 # Dashboard interactivo web en Streamlit
├── requirements.txt       # Dependencias del proyecto
└── src/
    ├── indicadores.py     # Cálculo vectorizado de VWAP diario y Volume Profile (POC)
    └── motor_backtest.py  # Motores de simulación de estrategias y gestión de riesgo
```

## 🧠 Estrategias Implementadas
1. **ORB 15m NY + VWAP:** Ruptura del rango inicial de los primeros 15 minutos de la sesión americana (09:30–09:44 NY) filtrada por posición frente al VWAP institucional diario.
2. **Reversión en Extremo Semanal:** Detección de barridos de liquidez sobre el máximo de la semana operativa previa con gestión de riesgo 1:1.

## ⚙️ Instalación y Ejecución
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```
