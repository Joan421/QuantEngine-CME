#  CME Quant Backtest, Kalman Filter & Monte Carlo Risk Engine


Plataforma modular de ingeniería de datos, econometría aplicada (**Filtro de Kalman 2D**), validación estadística (**Monte Carlo & Stress Testing**) y gestión de riesgo institucional (**Risk Parity**) desarrollada en **Python**. Diseñada para la ingesta, persistencia relacional y evaluación de modelos sobre +16 años de datos históricos de alta frecuencia (Futuros CME: ES, NQ, YM).
QuantEngine-CME — Plataforma de Ingeniería de Datos, Econometría y Backtesting Algorítmico (Python, Polars, FastAPI, SQL, Streamlit, Docker)
• Repositorio: https://github.com
• Ingeniería de Datos de Alto Rendimiento: Diseñé e implementé un pipeline columnar vectorizado con Polars y NumPy capaz de procesar +16 años de series temporales financieras minuto a minuto (Apache Parquet) con conversión de zonas horarias y cálculo de microestructura (Volume Profile / POC, VWAP y Cumulative Volume Delta).
• Arquitectura Backend & Persistencia Relacional: Desarrollé una API RESTful con FastAPI (documentada con OpenAPI/Swagger UI) y una capa de persistencia en SQLite / SQL para auditar ejecuciones, curvas de equidad y trazabilidad de operaciones, junto con exportación automatizada a Excel (OpenPyXL) y visualización interactiva en Streamlit / Plotly.
• Modelado Estadístico & Gestión de Riesgo: Implementé un modelo de arbitraje estadístico mediante Filtro de Kalman 2D en espacio de estados, asignación dinámica de capital por Paridad de Riesgo (Risk Parity) y validación de robustez mediante Simulación de Monte Carlo (1,000 escenarios Bootstrap) y pruebas de estrés de Bid-Ask Spread.
• Calidad de Software & DevOps (CI/CD): Escribí una suite de pruebas unitarias automatizadas con Pytest, contenedorización con Docker y flujos de integración continua en GitHub Actions.


##  Stack Tecnológico y Arquitectura
* **Lenguaje Core:** Python 3.12 / 3.14
* **Ingeniería de Datos:** Polars & NumPy (procesamiento columnar vectorizado sobre millones de registros en formato Apache Parquet).
* **Econometría & Validación Estadística:** Filtro de Kalman 2D en espacio de estados (sin *adaptive target drift*), Simulación Bootstrap de Monte Carlo (1,000 escenarios) y pruebas de estrés de *Bid-Ask Spread*.
* **Gestión de Riesgo Institucional:** Paridad de Riesgo (*Risk Parity*), *Volatility Targeting* (ATR), cortafuegos de pérdida diaria y control de *Drawdown*.
* **Persistencia & API:** SQLite3 / SQL y FastAPI + Uvicorn (OpenAPI / Swagger UI).
* **Calidad de Software (CI/CD):** Suite de pruebas automatizadas con **Pytest**, **Docker** y **GitHub Actions**.

## 📂 Estructura del Proyecto

    QuantEngine_CME/
    ├── .github/workflows/ci.yml                 # Integración continua automatizada (GitHub Actions + Pytest)
    ├── Dockerfile                               # Contenedorización lista para despliegue en producción
    ├── app.py                                   # Dashboard interactivo (Fondo $100k, Monte Carlo, Kalman y SQL)
    ├── api.py                                   # Servidor API RESTful (FastAPI) con Swagger UI
    ├── portafolio_institucional_combinado.py    # Motor de Paridad de Riesgo Multi-Estrategia
    ├── requirements.txt                         # Dependencias del entorno
    ├── data/                                    # Muestras reales recientes (2025-2026) listas para ejecución local
    ├── test/
    │   └── test_quant_engine.py                 # Pruebas unitarias automatizadas (Pytest)
    └── src/
        ├── auditoria_estadistica.py             # Simulación de Monte Carlo y Estrés de Bid-Ask Spread
        ├── database.py                          # Capa de persistencia relacional (SQLite / SQL)
        ├── indicadores.py                       # Cálculo vectorizado de VWAP institucional, CVD y Volume Profile (POC)
        ├── kalman_arbitrage.py                  # Arbitraje estadístico mediante Filtro de Kalman 2D
        └── motor_backtest.py                    # Motor de simulación cuantitativa y estrategias auditadas

##  Modelos Cuantitativos y Auditoría Estadística (2020–2026)
El motor centralizado consolida tres mesas descorrelacionadas bajo reglas estrictas de gestión institucional (*Risk Scaling 2.5x*, descuento de comisiones/slippage y cortafuegos automáticos), validado mediante **1,000 iteraciones de Monte Carlo (`p-valor < 0.01`)**:
* **Capital Inicial / Final ($100,000 USD):** `$298,533.98 USD` (**`+198.53%`** neto) | **Mediana Monte Carlo (P50):** `$330,662.66 USD`
* **Retorno Anualizado Compuesto (CAGR):** **`+17.07%` anual** | **Sharpe Ratio:** **`1.10`** | **Max Drawdown:** **`-16.56%`**

### Mesas Cuantitativas Activas:
1. **Swing Institutional Flow (`1H` — `NQ`):** Ruptura de **POC Semanal** (*Volume Profile*), **VWAP Semanal** y flujo positivo de **CVD** en mitad de semana (**`68.00%` Win Rate** en Ratio `1:1`).
2. **Ruptura Bajista de VWAP Institucional (`15m` — `ES`):** Pérdida de soporte dinámico en sesión regular americana (09:30–16:00 NY) tras dos cierres consecutivos bajo VWAP diario (**`56.26%` Win Rate** en Ratio `1:1`).
3. **Arbitraje Estadístico — Filtro de Kalman 2D (`15m` — `ES / NQ`):** Estimación recursiva del *Hedge Ratio* (\(\beta_t\)) e intercepto (\(\alpha_t\)) congelados al entrar para evitar sesgo de adaptación (**`52.50%` Win Rate** en Ratio `1:1`).

##  Despliegue Local y Docker

### Ejecución Local
    pip install -r requirements.txt
    python -m pytest -v
    python -m streamlit run app.py

### Ejecución con Docker
    docker build -t quant-engine-cme .
    docker run -p 8000:8000 quant-engine-cme
