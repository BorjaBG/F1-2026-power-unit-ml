"""Carga, preparación de features y evaluación del Gemelo Digital PIML 100 % causal."""

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.config import (
    ALL_CIRCUITS_PARQUET,
    FEAT_PIML,
    LEGACY_MODELS_DIR,
    MODEL_PROD_DIR,
    PIML_MODEL_NAME,
    SRC_DATA_DIR,
)
from src.utils.geometry import add_circuit_geo_context


def load_piml_model():
    """Carga el modelo sustituto PIML desde producción o el directorio legado.

    Busca ``lgbm_surrogate_piml.joblib`` primero en ``src/model/production/`` y,
    si no existe, hace fallback a ``models/``.

    Returns:
        tuple[Any, Path]: Par ``(modelo, ruta)`` con el objeto deserializado por
            ``joblib`` y la ruta exacta desde la que se cargó.

    Raises:
        FileNotFoundError: Si el archivo del modelo no existe en ninguno de los
            dos directorios.
    """
    for base in (MODEL_PROD_DIR, LEGACY_MODELS_DIR):
        path = base / PIML_MODEL_NAME
        if path.exists():
            return joblib.load(path), path
    raise FileNotFoundError(
        f"No se encontró {PIML_MODEL_NAME} en {MODEL_PROD_DIR} ni en {LEGACY_MODELS_DIR}."
    )


def load_circuit_dataframe(round_num: int) -> pd.DataFrame:
    """Carga los micro-sectores de una ronda desde Parquet o CSV de respaldo.

    Consulta primero ``data/processed/circuits_2026_all.parquet`` y, si no está
    disponible o no contiene la ronda, busca en ``src/data/test.csv`` y
    ``src/data/train.csv``.

    Args:
        round_num (int): Número de ronda del calendario 2026 (1-23).

    Returns:
        pd.DataFrame: Copia del DataFrame filtrado para la ronda solicitada.

    Raises:
        FileNotFoundError: Si la ronda no se encuentra en ninguna fuente de datos.

    Examples:
        df_baku = load_circuit_dataframe(15)  # doctest: +SKIP
    """
    if ALL_CIRCUITS_PARQUET.exists():
        df_all = pd.read_parquet(ALL_CIRCUITS_PARQUET)
        df_c = df_all[df_all["Round"] == round_num].copy()
        if not df_c.empty:
            return df_c

    for csv_name in ("test.csv", "train.csv"):
        csv_path = SRC_DATA_DIR / csv_name
        if csv_path.exists():
            df_csv = pd.read_csv(csv_path)
            df_c = df_csv[df_csv["Round"] == round_num].copy()
            if not df_c.empty:
                return df_c

    raise FileNotFoundError(
        f"Ronda {round_num} no encontrada en {ALL_CIRCUITS_PARQUET} ni en {SRC_DATA_DIR}."
    )


def prepare_piml_features(df_c: pd.DataFrame) -> pd.DataFrame:
    """Construye las features causales y el contexto geométrico global para el PIML.

    Calcula ``prev_speed``, ``prev_gear``, ``prev_mguk_limit`` y ``prev_ax`` por
    vuelta (cuando faltan), descarta filas sin estado previo, deriva el tiempo
    cinemático ``t_kin_prev`` y añade el contexto geométrico global (Forma A).

    Args:
        df_c (pd.DataFrame): DataFrame crudo de micro-sectores de un circuito.

    Returns:
        pd.DataFrame: Copia ordenada y filtrada lista para inferencia con ``FEAT_PIML``.
    """
    df = df_c.sort_values(["SessionType", "Driver", "LapNumber", "micro_sector"]).copy()
    grp = df.groupby(["SessionType", "Driver", "LapNumber"])
    if "prev_speed" not in df.columns or df["prev_speed"].isna().all():
        df["prev_speed"] = grp["speed_mean"].shift(1)
    if "prev_gear" not in df.columns or df["prev_gear"].isna().all():
        df["prev_gear"] = grp["gear_mean"].shift(1)
    if "prev_mguk_limit" not in df.columns or df["prev_mguk_limit"].isna().all():
        df["prev_mguk_limit"] = grp["mguk_limit_mean"].shift(1)
    df["prev_ax"] = grp["ax_mean"].shift(1).fillna(0.0)
    df = df.dropna(subset=["prev_speed", "prev_gear", "prev_mguk_limit"]).copy()
    df["t_kin_prev"] = 50.0 / np.maximum(df["prev_speed"] / 3.6, 10.0)
    df = add_circuit_geo_context(df, group_col=None)
    return df


def evaluate_piml(df_c: pd.DataFrame, surrogate_piml) -> tuple[pd.DataFrame, dict]:
    """Evalúa el gemelo digital PIML causal sobre los micro-sectores y vueltas de un circuito.

    Args:
        df_c (pd.DataFrame): DataFrame del circuito con tiempos reales por micro-sector.
        surrogate_piml: Modelo sustituto entrenado con método ``predict``.

    Returns:
        tuple[pd.DataFrame, dict]: Par ``(df, metrics)``, donde ``df`` incluye la
            columna ``y_pred_piml`` y ``metrics`` recoge ``n_sectors``, ``n_laps``,
            ``rmse_sector_s``, ``mae_sector_s``, ``r2_sector``, ``mae_lap_s`` y
            ``lap_err_pct``.
    """
    df = prepare_piml_features(df_c)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        df["y_pred_piml"] = np.clip(
            df["t_kin_prev"] + surrogate_piml.predict(df[FEAT_PIML]),
            0.15,
            10.0,
        )

    laps = df.groupby(["SessionType", "Driver", "LapNumber"], as_index=False).agg(
        real_s=("sector_time_s", "sum"),
        pred_s=("y_pred_piml", "sum"),
    )
    mae_lap = float(mean_absolute_error(laps["real_s"], laps["pred_s"]))
    metrics = {
        "n_sectors": len(df),
        "n_laps": len(laps),
        "rmse_sector_s": float(root_mean_squared_error(df["sector_time_s"], df["y_pred_piml"])),
        "mae_sector_s": float(mean_absolute_error(df["sector_time_s"], df["y_pred_piml"])),
        "r2_sector": float(r2_score(df["sector_time_s"], df["y_pred_piml"])),
        "mae_lap_s": mae_lap,
        "lap_err_pct": float(mae_lap / laps["real_s"].mean() * 100.0),
    }
    return df, metrics
