#  CME Quant Backtest & Market Microstructure Engine

Plataforma modular de ingeniería de datos, simulación cuantitativa (*backtesting*) y análisis de series temporales financieras desarrollada en **Python**. Diseñada para la ingesta, persistencia relacional y evaluación estadística de modelos de volatilidad, dispersión de precios y microestructura intradía sobre +16 años de datos históricos de alta frecuencia (Futuros CME: ES, NQ, YM).

<img width="1920" height="954" alt="Dashboard Analítico Streamlit" src="https://github.com/d677419a-7731-4368-8c11-27514a68a29f">

##  Stack Tecnológico y Arquitectura
* **Lenguaje Core:** Python 3.14
* **Ingeniería de Datos:** Polars & NumPy (procesamiento columnar vectorizado sobre millones de registros en formato Apache Parquet).
* **Persistencia Relacional:** SQLite3 / SQL (esquema normalizado para auditoría de ejecuciones, métricas de desempeño y trazabilidad de operaciones).
* **API RESTful:** FastAPI & Uvicorn (exposición de servicios de simulación en formato JSON con documentación OpenAPI / Swagger).
* **Capa de Presentación y Reportes:** Streamlit, Plotly & OpenPyXL (visualización interactiva de curvas de equidad y exportación automatizada a Excel).

##  Estructura del Proyecto
```text
QuantEngine_CME/
├── app.py                 # Interfaz analítica interactiva (Streamlit) y exportación .xlsx
├── api.py                 # Servidor API RESTful (FastAPI) con documentación Swagger UI
├── requirements.txt       # Dependencias del entorno
└── src/
    ├── database.py        # Capa de persistencia relacional (SQLite / SQL)
    ├── indicadores.py     # Cálculo vectorizado de VWAP institucional y Volume Profile (POC)
    └── motor_backtest.py  # Motor de simulación cuantitativa y gestión de riesgo
```

##  Modelos Cuantitativos Implementados

1. **Análisis de Dispersión en Apertura (ORB 15m + VWAP):** Evaluación estadística de rupturas de volatilidad durante los primeros 15 minutos de la sesión regular americana (09:30–09:44 NY), utilizando el precio promedio ponderado por volumen (VWAP) como referencia de equilibrio institucional.
2. **Reversión a la Media en Extremos de Liquidez Semanal:** Modelado de desviaciones sobre máximos de ciclos semanales previos bajo parámetros estrictos de control de riesgo (1:1) para evaluación de *drawdown* y estabilidad estadística.

##  Despliegue Local

### 1. Instalación de dependencias
```bash
pip install -r requirements.txt
```

### 2. Ejecución del Dashboard Analítico (Streamlit)
```bash
python -m streamlit run app.py
```

### 3. Ejecución del Servicio API REST (FastAPI)
```bash
python -m uvicorn api:app --reload
```
*Documentación interactiva disponible en:* `http://127.0.0.1:8000/docs`
<img width="1920" height="954" alt="image" src="https://github.com/user-attachments/assets/d677419a-7731-4368-8c11-27514a68a29f" />
<img width="1191" height="958" alt="image" src="https://github.com/user-attachments/assets/722ab24e-d2de-48a0-a906-da507b2d5333" />

