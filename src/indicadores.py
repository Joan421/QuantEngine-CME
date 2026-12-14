import numpy as np
import polars as pl

def agregar_vwap_diario(df: pl.DataFrame) -> pl.DataFrame:
    """Calcula el VWAP acumulado por día operativo CME (18:00 NY)."""
    df = df.with_columns(
        (((pl.col("high") + pl.col("low") + pl.col("close")) / 3.0) * pl.col("volume")).alias("pv")
    )
    return df.with_columns([
        pl.col("pv").cum_sum().over("dia_op").alias("cum_pv"),
        pl.col("volume").cum_sum().over("dia_op").alias("cum_vol"),
    ]).with_columns(
        pl.when(pl.col("cum_vol") > 0)
        .then(pl.col("cum_pv") / pl.col("cum_vol"))
        .otherwise(pl.col("close"))
        .alias("vwap")
    )

def calcular_poc_periodo(df_sub: pl.DataFrame, tick_size: float) -> float:
    """Calcula el Point of Control (POC) ponderado por volumen real."""
    precios = ((df_sub["high"] + df_sub["low"] + df_sub["close"]) / 3.0).to_numpy()
    vols = df_sub["volume"].to_numpy()
    niveles = np.round(precios / tick_size) * tick_size
    unicos, idx = np.unique(niveles, return_inverse=True)
    vol_nivel = np.bincount(idx, weights=vols)
    return float(unicos[np.argmax(vol_nivel)])
