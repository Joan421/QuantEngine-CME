import sqlite3
from datetime import datetime
from pathlib import Path

DB_PATH = Path("quant_cme.db")

def inicializar_bd():
    """Crea las tablas relacionales en SQLite si no existen."""
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS simulaciones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fecha_ejecucion TEXT NOT NULL,
                activo TEXT NOT NULL,
                estrategia TEXT NOT NULL,
                anio_inicio INTEGER NOT NULL,
                total_trades INTEGER NOT NULL,
                ganadas INTEGER NOT NULL,
                perdidas INTEGER NOT NULL,
                win_rate REAL NOT NULL,
                pnl_neto_usd REAL NOT NULL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS operaciones (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                simulacion_id INTEGER NOT NULL,
                fecha_trade TEXT NOT NULL,
                direccion TEXT NOT NULL,
                resultado TEXT NOT NULL,
                pnl_usd REAL NOT NULL,
                FOREIGN KEY (simulacion_id) REFERENCES simulaciones(id)
            )
        """)
        conn.commit()

def guardar_simulacion(activo: str, estrategia: str, anio_inicio: int, trades: list, riesgo_usd: float) -> int:
    """Guarda una simulación completa y todas sus operaciones en la base de datos SQL."""
    inicializar_bd()
    total = len(trades)
    ganadas = sum(1 for t in trades if t["res"] == "TP")
    perdidas = sum(1 for t in trades if t["res"] == "SL")
    win_rate = round((ganadas / total) * 100, 2) if total > 0 else 0.0
    pnl_neto = round(sum(t["r"] * riesgo_usd for t in trades), 2)
    ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO simulaciones (fecha_ejecucion, activo, estrategia, anio_inicio, total_trades, ganadas, perdidas, win_rate, pnl_neto_usd)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (ahora, activo, estrategia, anio_inicio, total, ganadas, perdidas, win_rate, pnl_neto))

        sim_id = cursor.lastrowid

        filas_ops = [
            (sim_id, t["fecha"], t["tipo"], t["res"], round(t["r"] * riesgo_usd, 2))
            for t in trades
        ]
        cursor.executemany("""
            INSERT INTO operaciones (simulacion_id, fecha_trade, direccion, resultado, pnl_usd)
            VALUES (?, ?, ?, ?, ?)
        """, filas_ops)
        conn.commit()
    return sim_id

def obtener_historial_simulaciones():
    """Consulta SQL para traer el historial guardado de simulaciones."""
    inicializar_bd()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, fecha_ejecucion, activo, estrategia, anio_inicio, total_trades, win_rate, pnl_neto_usd
            FROM simulaciones
            ORDER BY id DESC
            LIMIT 20
        """)
        columnas = [desc[0] for desc in cursor.description]
        return [dict(zip(columnas, fila)) for fila in cursor.fetchall()]
