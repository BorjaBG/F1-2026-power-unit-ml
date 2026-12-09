"""Geometría de trazado, curva oficial de derating FIA 2026 y ETL de micro-sectores."""

import numpy as np
import pandas as pd

from src.config import SECTOR_LEN_M


def mguk_limit_vec(v_kmh):
    """Curva oficial FIA 2026 de derating del MGU-K (kW) en función de la velocidad (km/h)."""
    v = np.asarray(v_kmh, dtype=float)
    return np.select(
        [v <= 290.0, (v > 290.0) & (v < 340.0), (v >= 340.0) & (v <= 345.0)],
        [350.0, np.maximum(0.0, 1800.0 - 5.0 * v), np.maximum(0.0, 6900.0 - 20.0 * v)],
        default=0.0,
    )


def compute_track_geometry(ref_lap, sector_len_m: int = SECTOR_LEN_M) -> pd.DataFrame:
    """Calcula curvatura local, curvatura a +150 m, pendiente y posición relativa desde (X, Y, Z)."""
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
    """Añade las 2 features geométricas globales (Forma A, 100 % zero-shot):
    `circuit_straight_pct` (curvatura < 0.002 rad/m) y `circuit_curv_mean`.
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
