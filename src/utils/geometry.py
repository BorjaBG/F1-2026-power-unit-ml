"""Geometría de trazado, curva oficial de derating FIA 2026 y ETL de micro-sectores."""

import numpy as np
import pandas as pd

from src.config import SECTOR_LEN_M


def mguk_limit_vec(v_kmh):
    """Calcula la curva oficial FIA 2026 de derating del MGU-K según la velocidad.

    Args:
        v_kmh (float | np.ndarray): Velocidad o arreglo de velocidades en km/h.

    Returns:
        np.ndarray: Límite máximo de potencia del MGU-K en kW para cada velocidad
            (350 kW hasta 290 km/h, rampa lineal hasta 345 km/h y 0 kW por encima).

    Examples:
        mguk_limit_vec([250, 300, 345, 350]).tolist()
        [350.0, 300.0, 0.0, 0.0]
    """
    v = np.asarray(v_kmh, dtype=float)
    return np.select(
        [v <= 290.0, (v > 290.0) & (v < 340.0), (v >= 340.0) & (v <= 345.0)],
        [350.0, np.maximum(0.0, 1800.0 - 5.0 * v), np.maximum(0.0, 6900.0 - 20.0 * v)],
        default=0.0,
    )


def compute_track_geometry(ref_lap, sector_len_m: int = SECTOR_LEN_M) -> pd.DataFrame:
    """Calcula la geometría por micro-sector a partir de una vuelta de referencia.

    Convierte las coordenadas ``(X, Y, Z)`` de FastF1 (décimas de metro) a metros
    y estima la curvatura local, la curvatura media a +150 m, la pendiente y la
    distancia relativa normalizada.

    Args:
        ref_lap (Any): Objeto vuelta de FastF1 con método ``get_telemetry``.
        sector_len_m (int, optional): Longitud de cada micro-sector en metros.
            Por defecto ``SECTOR_LEN_M``.

    Returns:
        pd.DataFrame: Tabla ordenada por ``micro_sector`` con las columnas
            ``micro_sector``, ``curvature``, ``curvature_ahead``, ``slope`` y ``rel_dist``.
    """
    tel = ref_lap.get_telemetry()[["Distance", "X", "Y", "Z"]].dropna().copy()
    tel["micro_sector"] = (tel["Distance"] // sector_len_m).astype(int)
    geo = (
        tel[tel["micro_sector"] >= 0]
        .groupby("micro_sector", as_index=False)[["X", "Y", "Z"]]
        .mean()
        .sort_values("micro_sector")
    )
    # FastF1 expresa X, Y, Z en décimas de metro
    x = geo["X"].to_numpy() / 10.0
    y = geo["Y"].to_numpy() / 10.0
    z = geo["Z"].to_numpy() / 10.0
    dx, dy, dz = np.gradient(x), np.gradient(y), np.gradient(z)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    ds = np.maximum(np.hypot(dx, dy), 1.0)

    curv = np.abs(dx * ddy - dy * ddx) / np.maximum((dx**2 + dy**2) ** 1.5, 1e-6)
    geo["curvature"] = np.clip(curv, 0.0, 0.1)
    geo["slope"] = np.clip(dz / ds, -0.25, 0.25)
    geo["curvature_ahead"] = (
        geo["curvature"].shift(-1).rolling(3, min_periods=1).mean().fillna(geo["curvature"])
    )
    geo["rel_dist"] = geo["micro_sector"] / max(int(geo["micro_sector"].max()), 1)
    return geo[["micro_sector", "curvature", "curvature_ahead", "slope", "rel_dist"]]


def add_circuit_geo_context(df: pd.DataFrame, group_col: str | None = "Round") -> pd.DataFrame:
    """Añade las dos features geométricas globales del circuito (Forma A, zero-shot).

    Agrega ``circuit_straight_pct`` (proporción de micro-sectores con curvatura
    inferior a ``0.002 rad/m``) y ``circuit_curv_mean`` (curvatura media).

    Args:
        df (pd.DataFrame): DataFrame con al menos las columnas ``micro_sector``
            y ``curvature``.
        group_col (str | None, optional): Columna identificadora de circuito para
            agrupar cuando hay varios Grandes Premios. Si es ``None`` o solo existe
            un valor único, se calcula sobre todo el DataFrame. Por defecto ``"Round"``.

    Returns:
        pd.DataFrame: Copia del DataFrame original con las columnas
            ``circuit_straight_pct`` y ``circuit_curv_mean`` añadidas.
    """
    out = df.copy()
    if group_col and group_col in out.columns and out[group_col].nunique() > 1:
        geo_ctx = (
            out.drop_duplicates([group_col, "micro_sector"])
            .groupby(group_col)["curvature"]
            .agg(
                circuit_straight_pct=lambda c: float((c < 0.002).mean()),
                circuit_curv_mean="mean",
            )
        )
        out = out.merge(geo_ctx, on=group_col, how="left")
    else:
        sec_geo = out.drop_duplicates("micro_sector")["curvature"]
        out["circuit_straight_pct"] = float((sec_geo < 0.002).mean())
        out["circuit_curv_mean"] = float(sec_geo.mean())
    return out
