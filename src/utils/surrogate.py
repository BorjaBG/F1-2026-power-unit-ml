"""Carga, preparación de features y evaluación del Gemelo Digital PIML 100 % causal."""

import urllib.request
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
from src.utils.geometry import add_circuit_geo_context, mguk_limit_vec

PARQUET_PUBLIC_URL = (
    "https://drive.google.com/uc?export=download&id=1mzleWPeq-9FHxUW_72eddNPuZYoNVRTB"
)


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


def load_circuit_dataframe(
    round_num: int,
    prepare_features: bool = False,
    auto_download: bool = False,
) -> pd.DataFrame:
    """Carga los micro-sectores de una ronda desde Parquet (filtrado PyArrow) o CSV.

    Consulta primero ``data/processed/circuits_2026_all.parquet`` filtrando por
    ronda directamente en PyArrow (menor uso de RAM y latencia). Si
    ``auto_download`` es ``True`` y el parquet no existe localmente, lo descarga
    de forma atómica desde el enlace público del dataset. Como respaldo, busca
    en ``src/data/test.csv`` y ``src/data/train.csv``.

    Args:
        round_num (int): Número de ronda del calendario 2026 (1-23).
        prepare_features (bool, optional): Si es ``True``, aplica
            :func:`prepare_piml_features` antes de devolver el DataFrame.
            Por defecto ``False``.
        auto_download (bool, optional): Si es ``True``, descarga el archivo
            parquet público automáticamente si no existe en disco. Por defecto
            ``False``.

    Returns:
        pd.DataFrame: Copia del DataFrame filtrado para la ronda solicitada
            (opcionalmente con las features causales PIML ya preparadas).

    Raises:
        FileNotFoundError: Si la ronda no se encuentra en ninguna fuente de datos.

    Examples:
        df_baku = load_circuit_dataframe(15)  # doctest: +SKIP
    """
    rnd = int(round_num)
    if auto_download and (
        not ALL_CIRCUITS_PARQUET.exists() or ALL_CIRCUITS_PARQUET.stat().st_size <= 1_000_000
    ):
        ALL_CIRCUITS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = ALL_CIRCUITS_PARQUET.with_suffix(".parquet.tmp")
        urllib.request.urlretrieve(PARQUET_PUBLIC_URL, tmp_path)
        tmp_path.replace(ALL_CIRCUITS_PARQUET)

    df_c = pd.DataFrame()
    if ALL_CIRCUITS_PARQUET.exists():
        df_c = pd.read_parquet(ALL_CIRCUITS_PARQUET, filters=[("Round", "==", rnd)]).copy()

    if df_c.empty:
        for csv_name in ("test.csv", "train.csv"):
            csv_path = SRC_DATA_DIR / csv_name
            if csv_path.exists():
                df_csv = pd.read_csv(csv_path)
                cand = df_csv[df_csv["Round"] == rnd].copy()
                if not cand.empty:
                    df_c = cand
                    break

    if df_c.empty:
        raise FileNotFoundError(
            f"Ronda {rnd} no encontrada en {ALL_CIRCUITS_PARQUET} ni en {SRC_DATA_DIR}."
        )
    return prepare_piml_features(df_c) if prepare_features else df_c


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


def build_piml_lookup_table(df_circuit: pd.DataFrame, piml_model) -> dict:
    """Agrega micro-sectores limpios y precalcula la tabla lookup de tiempos PIML.

    Prioriza ``SessionType == "R"`` y aplica fallback automático a ``"Q"`` (o al
    dataset completo) si la telemetría de carrera es escasa o está degradada
    (menos de 500 filas, deceleración mínima ``> -1.0 m/s²`` o más del 50 % de
    sectores en frenada, como ocurre en R11 Hungría).

    Args:
        df_circuit (pd.DataFrame): Telemetría del circuito con features PIML
            preparadas mediante :func:`prepare_piml_features`.
        piml_model: Modelo sustituto LightGBM PIML cargado con método ``predict``.

    Returns:
        dict: Diccionario con ``sec_stats``, ``session_used``, ``speed_grid``,
            ``preds`` (matriz ``n_sec × len(speed_grid)``) y ``t_ref``.
    """
    def _agg(df_sub: pd.DataFrame) -> pd.DataFrame:
        """Agrega estadísticas medianas por micro-sector para una sesión dada.

        Args:
            df_sub (pd.DataFrame): Telemetría filtrada por sesión de un circuito.

        Returns:
            pd.DataFrame: Tabla ordenada de micro-sectores con al menos 3 observaciones.
        """
        return (
            df_sub.groupby("micro_sector", as_index=False)
            .agg(
                n=("sector_time_s", "count"),
                speed_mean=("speed_mean", "median"),
                gear_mean=("gear_mean", "median"),
                prev_ax=("prev_ax", "median"),
                ax_mean=("ax_mean", "median"),
                curvature=("curvature", "median"),
                curvature_ahead=("curvature_ahead", "median"),
                slope=("slope", "median"),
                rel_dist=("rel_dist", "median"),
                throttle_mean=("throttle_mean", "median"),
                brake_pct=("brake_pct", "median"),
            )
            .query("n >= 3")
            .sort_values("micro_sector")
            .reset_index(drop=True)
        )

    race_df = df_circuit[df_circuit["SessionType"] == "R"].copy()
    sec_stats = _agg(race_df) if len(race_df) >= 500 else pd.DataFrame()
    session_used = "R"
    if (
        sec_stats.empty
        or float(sec_stats["ax_mean"].min()) > -1.0
        or float((sec_stats["brake_pct"] > 0.25).mean()) > 0.50
    ):
        q_df = df_circuit[df_circuit["SessionType"] == "Q"].copy()
        if len(q_df) >= 500:
            sec_stats = _agg(q_df)
            session_used = "Q (fallback)"
        else:
            sec_stats = _agg(df_circuit)
            session_used = "ALL (fallback)"

    n_sec = len(sec_stats)
    speed_grid = np.arange(50.0, 355.0, 5.0)
    c_straight_pct = float((sec_stats["curvature"] < 0.002).mean())
    c_curv_mean = float(sec_stats["curvature"].mean())

    rows = []
    for _, row in sec_stats.iterrows():
        for v in speed_grid:
            rows.append(
                {
                    "prev_speed": v,
                    "prev_gear": row["gear_mean"],
                    "prev_mguk_limit": float(mguk_limit_vec(v)),
                    "prev_ax": float(row["prev_ax"]),
                    "t_kin_prev": 50.0 / max(v / 3.6, 10.0),
                    "curvature": row["curvature"],
                    "curvature_ahead": row["curvature_ahead"],
                    "slope": row["slope"],
                    "rel_dist": row["rel_dist"],
                    "throttle_mean": row["throttle_mean"],
                    "brake_pct": row["brake_pct"],
                    "LapNumber": 25,
                    "circuit_straight_pct": c_straight_pct,
                    "circuit_curv_mean": c_curv_mean,
                    "SessionType": "R",
                    "Compound": "MEDIUM",
                }
            )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        t_kin_grid = np.array([50.0 / max(v / 3.6, 10.0) for v in speed_grid])
        preds = t_kin_grid[None, :] + piml_model.predict(pd.DataFrame(rows)[FEAT_PIML]).reshape(
            n_sec, len(speed_grid)
        )
        t_ref = np.array(
            [float(np.interp(sec_stats.loc[i, "speed_mean"], speed_grid, preds[i])) for i in range(n_sec)]
        )

    return {
        "sec_stats": sec_stats,
        "session_used": session_used,
        "speed_grid": speed_grid,
        "preds": preds,
        "t_ref": t_ref,
    }
