# 📊 CME Quant Backtest Engine

Motor modular de análisis cuantitativo, procesamiento de series temporales y simulación histórica (backtesting) desarrollado en Python. Diseñado para la ingesta, limpieza y evaluación estadística de escenarios de riesgo, volatilidad y comportamiento intradía sobre más de 16 años de datos financieros de alta frecuencia (ES, NQ, YM - CME Globex).

## 🚀 Arquitectura y Tecnologías
* **Lenguaje:** Python 3.14
* **Procesamiento de Datos:** Polars & NumPy (procesamiento columnar de +16 años de series temporales minuto a minuto en formato Apache Parquet).
* **Visualización e Interfaz Web:** Streamlit & Plotly.
* **Ingesta de Datos:** API Histórica de Databento (`GLBX.MDP3`).

## Estructura del Proyecto
```text
QuantEngine_CME/
├── app.py                 # Dashboard interactivo web en Streamlit
├── requirements.txt       # Dependencias del proyecto
└── src/
    ├── indicadores.py     # Cálculo vectorizado de VWAP diario y Volume Profile (POC)
    └── motor_backtest.py  # Motores de simulación de estrategias y gestión de riesgo
```
## Modelos y Escenarios Evaluados

1. Análisis de Volatilidad en Apertura (ORB 15m + VWAP): Evaluación estadística de la dispersión de precios en los primeros 15 minutos de la sesión americana (09:30–09:44 NY), utilizando el precio promedio ponderado por volumen (VWAP) como referencia de equilibrio institucional.
2. Detección de Valores Atípicos y Control de Riesgo: Identificación de desviaciones extremas respecto a máximos semanales previos, aplicando reglas estrictas de exposición y relación riesgo-beneficio (1:1) para medir el drawdown y la estabilidad del portafolio.


## ⚙️ Instalación y Ejecución
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```
