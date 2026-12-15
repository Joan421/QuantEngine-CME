#  CME Quant Backtest & Market Microstructure Engine

Plataforma modular de ingeniería de datos, simulación cuantitativa (*backtesting*) y análisis de series temporales financieras desarrollada en **Python**. Diseñada para la ingesta, persistencia relacional y evaluación estadística de modelos de volatilidad, rupturas de correlación y microestructura intradía sobre +16 años de datos históricos de alta frecuencia (Futuros CME: ES, NQ, YM).

##  Stack Tecnológico y Arquitectura
* **Lenguaje Core:** Python 3.14
* **Ingeniería de Datos:** Polars & NumPy (procesamiento columnar vectorizado sobre millones de registros en formato Apache Parquet).
* **Persistencia Relacional:** SQLite3 / SQL (esquema normalizado para auditoría de ejecuciones, métricas de desempeño y trazabilidad de operaciones).
* **API RESTful:** FastAPI & Uvicorn (exposición de microservicios de simulación en formato JSON con documentación OpenAPI / Swagger UI).
* **Capa de Presentación y Reportes:** Streamlit, Plotly & OpenPyXL (visualización interactiva de curvas de equidad y exportación automatizada a Excel).

##  Estructura del Proyecto

    QuantEngine_CME/
    ├── app.py                 # Interfaz analítica interactiva (Streamlit) y exportación .xlsx
    ├── api.py                 # Servidor API RESTful (FastAPI v1.1.0) con Swagger UI
    ├── requirements.txt       # Dependencias del entorno
    └── src/
        ├── database.py        # Capa de persistencia relacional (SQLite / SQL)
        ├── indicadores.py     # Cálculo vectorizado de VWAP institucional y Volume Profile (POC)
        └── motor_backtest.py  # Motor de simulación cuantitativa, Pairs Breakout y gestión de riesgo

##  Modelos Cuantitativos Implementados
1. **Ruptura Bajista de VWAP Institucional (`15m` — Solo Ventas, 2 Velas):** Modelado de pérdida de soporte dinámico en sesión regular americana (09:30–16:00 NY). Requiere confirmación de dos cierres consecutivos en intervalos de 15 minutos por debajo del VWAP diario tras abrir sobre equilibrio, fijando el control de riesgo en el extremo máximo de sesión (`Ratio 1:1`).
2. **Ruptura de Momentum Estadístico / Pairs Breakout (`ES` / `NQ`):** Modelado de continuación sobre el *spread* relativo entre los futuros del S&P 500 y Nasdaq-100 en intervalos de 15 minutos, utilizando normalización *Z-Score* ($\pm 2.0\sigma$) sobre ventanas móviles para capturar divergencias direccionales con niveles fijos de control de riesgo (`1:1`).
3. **Análisis de Dispersión en Apertura (`ORB 15m + VWAP`):** Evaluación estadística de rupturas de volatilidad durante los primeros 15 minutos de la sesión regular americana (09:30–09:44 NY), utilizando el VWAP acumulado como referencia de equilibrio institucional.
4. **Reversión a la Media en Extremos de Liquidez Semanal:** Modelado de desviaciones sobre máximos de ciclos semanales previos bajo parámetros estrictos de control de riesgo (`1:1`) para evaluación de *drawdown* y estabilidad estadística.

##  Despliegue Local

### 1. Instalación de dependencias

    pip install -r requirements.txt

### 2. Ejecución del Dashboard Analítico (Streamlit)

    python -m streamlit run app.py

### 3. Ejecución del Servicio API REST (FastAPI)

    python -m uvicorn api:app --reload

* **Documentación interactiva (Swagger UI):** `http://127.0.0.1:8000/docs`
* **Endpoint de Arbitraje / Pairs Breakout:** `GET /simular?estrategia=VWAP_15M` | `GET /pairs-trading` | `GET /historial-sql`

<img width="1920" height="954" alt="image" src="https://github.com/user-attachments/assets/d677419a-7731-4368-8c11-27514a68a29f" />
<img width="1191" height="958" alt="image" src="https://github.com/user-attachments/assets/722ab24e-d2de-48a0-a906-da507b2d5333" />

