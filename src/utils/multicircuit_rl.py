"""Entorno e inferencia del agente RL generalista multi-circuito (FIA F1 2026)."""

import urllib.request
import warnings
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

from src.config import (
    ALL_CIRCUITS_PARQUET,
    BRAKE_HARVEST_KW,
    CIRCUITS_2026,
    EMPTY_CAR_WEIGHT_KG,
    FEAT_PIML,
    FUEL_BURN_LAP_KG,
    FUEL_START_KG,
    FUEL_TIME_PENALTY_S_PER_KG,
    LEGACY_MODELS_DIR,
    MODEL_PROD_DIR,
    RL_DEPLETED_PENALTY,
    RL_FINISH_DEFICIT_PENALTY,
    RL_TRAIN_LAPS,
    SOC_INIT_MJ,
    SOC_MAX_MJ,
    SOC_TARGET_MJ,
    SUPER_CLIPPING_KW,
    SUPER_CLIPPING_SPEED_KMH,
)
from src.utils.geometry import mguk_limit_vec
from src.utils.surrogate import load_circuit_dataframe, prepare_piml_features

MULTICIRCUIT_MODEL_CANDIDATES = (
    MODEL_PROD_DIR / "sac_multicircuit_2026_actor.npz",
    MODEL_PROD_DIR / "sac_multicircuit_2026.zip",
    LEGACY_MODELS_DIR / "sac_multicircuit_7train.zip",
    LEGACY_MODELS_DIR / "sac_multicircuit_v1.zip",
)


class NumpySACActor:
    """Actor determinista de SAC ejecutado en NumPy puro (sin PyTorch en inferencia)."""

    def __init__(self, npz_path: Path):
        """Carga matrices de pesos y sesgos del actor desde un archivo ``.npz``.

        Args:
            npz_path (Path): Ruta al archivo ``.npz`` con pesos del actor SAC.
        """
        data = np.load(npz_path)
        self.n_hidden = int(data["n_hidden"][0])
        self.weights = [data[f"W{k}"].T.astype(np.float32) for k in range(self.n_hidden)]
        self.biases = [data[f"b{k}"].astype(np.float32) for k in range(self.n_hidden)]
        self.w_mu = data["W_mu"].T.astype(np.float32)
        self.b_mu = data["b_mu"].astype(np.float32)

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        """Calcula la acción continua determinista ``[-1, 1]`` en NumPy puro.

        Args:
            obs (np.ndarray): Vector de observación de 15 componentes.
            deterministic (bool, optional): Mantenido por compatibilidad con SB3.

        Returns:
            tuple[np.ndarray, None]: Par ``(acción, None)`` idéntico a ``SAC.predict``.
        """
        x = np.asarray(obs, dtype=np.float32)
        for w, b in zip(self.weights, self.biases):
            x = np.maximum(0.0, x @ w + b)
        action = np.tanh(x @ self.w_mu + self.b_mu).astype(np.float32)
        return action, None

PARQUET_PUBLIC_URL = (
    "https://drive.google.com/uc?export=download&id=1mzleWPeq-9FHxUW_72eddNPuZYoNVRTB"
)


def ensure_parquet_available() -> Path:
    """Garantiza que ``circuits_2026_all.parquet`` existe localmente.

    Si el archivo no está en disco (p. ej. en un contenedor nuevo de Hugging Face
    Spaces sin Git LFS), lo descarga una única vez desde el enlace público de
    Google Drive de forma atómica.

    Returns:
        Path: Ruta local al archivo ``circuits_2026_all.parquet``.
    """
    if ALL_CIRCUITS_PARQUET.exists() and ALL_CIRCUITS_PARQUET.stat().st_size > 1_000_000:
        return ALL_CIRCUITS_PARQUET

    ALL_CIRCUITS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ALL_CIRCUITS_PARQUET.with_suffix(".parquet.tmp")
    urllib.request.urlretrieve(PARQUET_PUBLIC_URL, tmp_path)
    tmp_path.replace(ALL_CIRCUITS_PARQUET)
    return ALL_CIRCUITS_PARQUET


def load_multicircuit_model(model_path: str | Path | None = None):
    """Carga el agente SAC generalista multi-circuito desde producción o respaldo local.

    Si ``model_path`` es ``None``, busca por orden en ``src/model/production/``
    (``sac_multicircuit_2026.zip``) y en ``models/`` (``sac_multicircuit_7train.zip``,
    ``sac_multicircuit_v1.zip``).

    Args:
        model_path (str | Path | None, optional): Ruta explícita al archivo ``.zip``
            del modelo SAC. Por defecto ``None``.

    Returns:
        tuple[SAC, Path]: Par ``(modelo_sac, ruta)`` cargado en CPU.

    Raises:
        FileNotFoundError: Si no se encuentra ningún archivo de modelo válido.
    """
    candidates = [Path(model_path)] if model_path is not None else list(MULTICIRCUIT_MODEL_CANDIDATES)
    for path in candidates:
        if path.exists():
            if path.suffix == ".npz":
                return NumpySACActor(path), path
            from stable_baselines3 import SAC

            return SAC.load(path, device="cpu"), path
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"No se encontró modelo SAC multi-circuito en: {searched}")


def load_circuit_round_fast(round_num: int) -> pd.DataFrame:
    """Carga únicamente los micro-sectores de una ronda y prepara features PIML.

    Aprovecha el filtrado por columna de PyArrow sobre ``circuits_2026_all.parquet``
    para reducir memoria y latencia en aplicaciones interactivas, con respaldo en
    :func:`src.utils.surrogate.load_circuit_dataframe`.

    Args:
        round_num (int): Número de ronda del calendario F1 2026 (1 a 23).

    Returns:
        pd.DataFrame: DataFrame de la ronda listo con features causales PIML.
    """
    parquet_path = ensure_parquet_available()
    if parquet_path.exists():
        df_c = pd.read_parquet(parquet_path, filters=[("Round", "==", int(round_num))])
        if not df_c.empty:
            return prepare_piml_features(df_c)
    return prepare_piml_features(load_circuit_dataframe(int(round_num)))


def _aggregate_sector_stats(df_sub: pd.DataFrame) -> pd.DataFrame:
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


def build_circuit_pack(df_circuit: pd.DataFrame, round_num: int, piml_model) -> dict:
    """Precomputa estadísticas de micro-sectores, lookup PIML y features de lookahead.

    Incluye validación automática de calidad de telemetría: si la sesión ``R`` tiene
    menos de 500 filas, deceleración máxima ``ax_min > -1.0`` o más del 50 % de
    micro-sectores en frenada (caso de R11 Hungría), realiza fallback automático a
    ``SessionType == "Q"``.

    Args:
        df_circuit (pd.DataFrame): Telemetría del circuito ya preparada con
            :func:`src.utils.surrogate.prepare_piml_features`.
        round_num (int): Número de ronda del calendario F1 2026 (1 a 23).
        piml_model: Modelo sustituto LightGBM PIML cargado.

    Returns:
        dict: Paquete ligero con ``sec_stats``, ``speed_grid``, ``preds``, ``t_ref``,
            arrays circulares de lookahead y metadatos FIA del circuito.
    """
    name, role, cat, max_harvest_mj, max_power_kw = CIRCUITS_2026[int(round_num)]

    race_df = df_circuit[df_circuit["SessionType"] == "R"].copy()
    sec_stats = _aggregate_sector_stats(race_df) if len(race_df) >= 500 else pd.DataFrame()
    session_used = "R"
    if (
        sec_stats.empty
        or float(sec_stats["ax_mean"].min()) > -1.0
        or float((sec_stats["brake_pct"] > 0.25).mean()) > 0.50
    ):
        q_df = df_circuit[df_circuit["SessionType"] == "Q"].copy()
        if len(q_df) >= 500:
            sec_stats = _aggregate_sector_stats(q_df)
            session_used = "Q (fallback)"
        else:
            sec_stats = _aggregate_sector_stats(df_circuit)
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

    curv_arr = sec_stats["curvature"].to_numpy(dtype=np.float32)
    thr_arr = sec_stats["throttle_mean"].to_numpy(dtype=np.float32)
    brk_arr = sec_stats["brake_pct"].to_numpy(dtype=np.float32) > 0.25

    curv_la_150 = np.zeros(n_sec, dtype=np.float32)
    thr_la_150 = np.zeros(n_sec, dtype=np.float32)
    thr_la_400 = np.zeros(n_sec, dtype=np.float32)
    dist_next_brake = np.ones(n_sec, dtype=np.float32)

    max_horizon = 20  # 20 micro-sectores = 1.000 m
    for i in range(n_sec):
        idx_3 = [(i + k) % n_sec for k in range(1, 4)]
        idx_8 = [(i + k) % n_sec for k in range(1, 9)]
        curv_la_150[i] = float(np.mean(curv_arr[idx_3]))
        thr_la_150[i] = float(np.mean(thr_arr[idx_3]))
        thr_la_400[i] = float(np.mean(thr_arr[idx_8]))

        found = max_horizon
        for step_ahead in range(1, max_horizon + 1):
            if brk_arr[(i + step_ahead) % n_sec]:
                found = step_ahead
                break
        dist_next_brake[i] = found / float(max_horizon)

    # Extraer tiempos de vuelta reales limpios (sin vueltas de pit/SC) para validación física
    lap_src = race_df if len(race_df) >= 500 else df_circuit
    if "LapTime_s" in lap_src.columns:
        raw_laps = (
            lap_src.groupby(["Driver", "LapNumber"], as_index=False)["LapTime_s"]
            .first()["LapTime_s"]
            .dropna()
            .to_numpy(dtype=np.float32)
        )
        raw_laps = raw_laps[raw_laps > 40.0]
        if len(raw_laps) >= 5:
            med0 = float(np.median(raw_laps))
            clean_laps = raw_laps[(raw_laps >= 0.85 * med0) & (raw_laps <= 1.12 * med0)]
            if len(clean_laps) < 5:
                clean_laps = raw_laps
            real_median_lap_s = float(np.median(clean_laps))
            real_p10_lap_s = float(np.percentile(clean_laps, 10))
        else:
            clean_laps = np.array([], dtype=np.float32)
            real_median_lap_s = float("nan")
            real_p10_lap_s = float("nan")
    else:
        clean_laps = np.array([], dtype=np.float32)
        real_median_lap_s = float("nan")
        real_p10_lap_s = float("nan")

    return {
        "round": int(round_num),
        "name": name,
        "role": role,
        "category": cat,
        "session_used": session_used,
        "max_harvest_mj": float(max_harvest_mj),
        "max_power_kw": float(max_power_kw),
        "n_sectors": n_sec,
        "sec_stats": sec_stats,
        "speed_mean": sec_stats["speed_mean"].to_numpy(dtype=np.float32),
        "ax_mean": sec_stats["ax_mean"].to_numpy(dtype=np.float32),
        "curvature": curv_arr,
        "curvature_ahead": sec_stats["curvature_ahead"].to_numpy(dtype=np.float32),
        "rel_dist": sec_stats["rel_dist"].to_numpy(dtype=np.float32),
        "throttle_mean": thr_arr,
        "brake_pct": sec_stats["brake_pct"].to_numpy(dtype=np.float32),
        "speed_grid": speed_grid,
        "preds": preds,
        "t_ref": t_ref,
        "curv_la_150": curv_la_150,
        "thr_la_150": thr_la_150,
        "thr_la_400": thr_la_400,
        "dist_next_brake": dist_next_brake,
        "real_lap_times": clean_laps,
        "real_median_lap_s": real_median_lap_s,
        "real_p10_lap_s": real_p10_lap_s,
    }


class MultiCircuit2026Env(gym.Env):
    """Entorno Gymnasium multi-circuito de gestión MGU-K continuo (FIA 2026)."""

    def __init__(
        self,
        packs_by_round: dict,
        rounds: list[int],
        n_laps: int = RL_TRAIN_LAPS,
        fixed_round: int | None = None,
        proportional_braking: bool = True,
        randomize_fuel: bool = False,
        randomize_soc_init: bool = False,
        randomize_limits: bool = False,
        override_soc_init_mj: float | None = None,
        override_max_harvest_mj: float | None = None,
        override_max_power_kw: float | None = None,
    ):
        """Inicializa el entorno multi-circuito con observación agnóstica de 15 dims.

        Args:
            packs_by_round (dict): Diccionario ``round -> circuit_pack``.
            rounds (list[int]): Lista de rondas elegibles en ``reset()``.
            n_laps (int, optional): Vueltas por episodio. Por defecto ``RL_TRAIN_LAPS``.
            fixed_round (int | None, optional): Si se indica, fija siempre esa ronda.
            proportional_braking (bool, optional): Si ``True``, aplica frenada regenerativa
                proporcional (*trail braking*). Por defecto ``True``.
            randomize_fuel (bool, optional): Si ``True``, aleatoriza combustible en ``[10, 100]`` kg.
            randomize_soc_init (bool, optional): Si ``True``, aleatoriza ``soc_init`` en ``[1.0, 3.5]`` MJ.
            randomize_limits (bool, optional): Si ``True``, perturba ``max_harvest_mj`` en
                ``[6.5, 9.0]`` MJ con probabilidad 25 %.
            override_soc_init_mj (float | None, optional): Fuerza ``soc_init_mj`` en evaluación.
            override_max_harvest_mj (float | None, optional): Fuerza ``max_harvest_lap_mj`` en evaluación.
            override_max_power_kw (float | None, optional): Fuerza ``max_power_kw`` en evaluación.
        """
        super().__init__()
        self.packs_by_round = packs_by_round
        self.rounds = [int(r) for r in rounds]
        self.n_laps = int(n_laps)
        self.fixed_round = int(fixed_round) if fixed_round is not None else None
        self.proportional_braking = bool(proportional_braking)
        self.randomize_fuel = bool(randomize_fuel)
        self.randomize_soc_init = bool(randomize_soc_init)
        self.randomize_limits = bool(randomize_limits)
        self.override_soc_init_mj = override_soc_init_mj
        self.override_max_harvest_mj = override_max_harvest_mj
        self.override_max_power_kw = override_max_power_kw

        self.empty_weight_kg = EMPTY_CAR_WEIGHT_KG
        self.fuel_start_kg = FUEL_START_KG
        self.fuel_burn_lap = FUEL_BURN_LAP_KG
        self.soc_max_mj = SOC_MAX_MJ
        self.soc_target_mj = SOC_TARGET_MJ

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=2.5, shape=(15,), dtype=np.float32)

        init_r = self.fixed_round if self.fixed_round is not None else self.rounds[0]
        self.pack = self.packs_by_round[init_r]
        self.current_round = init_r
        self.n_sectors = self.pack["n_sectors"]
        self.max_harvest_lap_mj = self.pack["max_harvest_mj"]
        self.max_power_kw = self.pack["max_power_kw"]

    def _get_obs(self) -> np.ndarray:
        """Construye el vector normalizado de 15 componentes agnóstico al circuito.

        Returns:
            np.ndarray: Vector ``float32`` con estado físico, horizonte hacia delante
                (``+150 m``, ``+400 m``, distancia a frenada) y contexto reglamentario FIA.
        """
        p = self.pack
        i = min(self.sector, self.n_sectors - 1)
        return np.array(
            [
                1.0 - float(p["rel_dist"][i]),
                self.speed_kmh / 350.0,
                self.soc_mj / self.soc_max_mj,
                self.harvested_mj / max(self.max_harvest_lap_mj, 0.1),
                float(p["curvature"][i]) * 20.0,
                float(p["curvature_ahead"][i]) * 20.0,
                float(p["throttle_mean"][i]) / 100.0,
                1.0 if p["brake_pct"][i] > 0.25 else 0.0,
                self.fuel_kg / 110.0,
                float(p["curv_la_150"][i]) * 20.0,
                float(p["thr_la_150"][i]) / 100.0,
                float(p["thr_la_400"][i]) / 100.0,
                float(p["dist_next_brake"][i]),
                self.max_harvest_lap_mj / 8.5,
                self.max_power_kw / 350.0,
            ],
            dtype=np.float32,
        )

    def reset(self, seed=None, options=None):
        """Reinicia el episodio seleccionando circuito y condiciones iniciales.

        Args:
            seed (int | None, optional): Semilla aleatoria de Gymnasium.
            options (dict | None, optional): Opciones de reinicio (admite ``{"round": r}``).

        Returns:
            tuple[np.ndarray, dict]: Observación inicial y diccionario con ``round``.
        """
        super().reset(seed=seed)
        if options and "round" in options:
            r = int(options["round"])
        elif self.fixed_round is not None:
            r = int(self.fixed_round)
        else:
            r = int(self.rounds[int(self.np_random.integers(0, len(self.rounds)))])

        self.pack = self.packs_by_round[r]
        self.current_round = r
        self.n_sectors = self.pack["n_sectors"]

        self.max_harvest_lap_mj = (
            float(self.override_max_harvest_mj)
            if self.override_max_harvest_mj is not None
            else self.pack["max_harvest_mj"]
        )
        self.max_power_kw = (
            float(self.override_max_power_kw)
            if self.override_max_power_kw is not None
            else self.pack["max_power_kw"]
        )
        if self.randomize_limits and self.override_max_harvest_mj is None:
            if float(self.np_random.random()) < 0.25:
                self.max_harvest_lap_mj = float(self.np_random.uniform(6.5, 9.0))

        self.sector = 0
        self.lap = 0
        if self.override_soc_init_mj is not None:
            self.soc_mj = float(self.override_soc_init_mj)
        elif self.randomize_soc_init:
            self.soc_mj = float(self.np_random.uniform(1.0, 3.5))
        else:
            self.soc_mj = SOC_INIT_MJ

        self.harvested_mj = 0.0
        self.fuel_kg = (
            float(self.np_random.uniform(10.0, 100.0)) if self.randomize_fuel else self.fuel_start_kg
        )
        self.speed_kmh = float(self.pack["speed_mean"][0])
        self.total_time_s = 0.0
        self.curr_lap_time = 0.0
        self.depleted_steps = 0
        self.lap_times = []
        self.soc_by_lap = []
        return self._get_obs(), {"round": r}

    def step(self, action):
        """Avanza un micro-sector aplicando la física MGU-K continua de F1 2026.

        Args:
            action (np.ndarray | float): Acción continua en ``[-1, 1]``.

        Returns:
            tuple[np.ndarray, float, bool, bool, dict]: Tupla estándar de Gymnasium
                ``(obs, reward, terminated, truncated, info)``.
        """
        p = self.pack
        i = self.sector
        fuel_delta_t = ((self.fuel_kg - 50.0) * FUEL_TIME_PENALTY_S_PER_KG) / self.n_sectors
        t_base = max(0.12, float(np.interp(self.speed_kmh, p["speed_grid"], p["preds"][i])) + fuel_delta_t)
        v_ms = max(self.speed_kmh / 3.6, 12.0)
        p_max_kw = min(float(mguk_limit_vec(self.speed_kmh)), self.max_power_kw)
        car_mass = self.empty_weight_kg + self.fuel_kg
        brake_pct = float(p["brake_pct"][i])
        is_braking = brake_pct > 0.25
        is_full_gas = float(p["throttle_mean"][i]) >= 70.0
        ref_deploy_kw = 0.50 * p_max_kw if is_full_gas else 0.0
        depleted = False

        if is_braking:
            if self.proportional_braking:
                p_kin_brake_kw = (car_mass * v_ms * max(0.0, -float(p["ax_mean"][i]))) / 1000.0
                p_avail_kw = min(abs(BRAKE_HARVEST_KW) * brake_pct, 0.40 * p_kin_brake_kw)
                p_kw = -min(abs(BRAKE_HARVEST_KW), p_avail_kw)
            else:
                p_kw = BRAKE_HARVEST_KW
        else:
            a = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -1.0, 1.0))
            if not is_full_gas:
                p_kw = 0.15 * p_max_kw * max(0.0, (a - 0.5) * 2.0)
            elif a >= 0.0:
                p_kw = a * p_max_kw
            else:
                p_kw = (-a) * SUPER_CLIPPING_KW if self.speed_kmh > SUPER_CLIPPING_SPEED_KMH else 0.0

        energy_mj = (p_kw * t_base) / 1000.0
        if energy_mj > 0:
            if self.soc_mj < energy_mj:
                p_kw = (self.soc_mj * 1000.0) / max(t_base, 0.1)
                self.soc_mj = 0.0
                depleted = True
                self.depleted_steps += 1
            else:
                self.soc_mj -= energy_mj
        else:
            allowed = max(
                0.0,
                min(-energy_mj, self.max_harvest_lap_mj - self.harvested_mj, self.soc_max_mj - self.soc_mj),
            )
            self.soc_mj += allowed
            self.harvested_mj += allowed
            p_kw = -(allowed * 1000.0) / max(t_base, 0.1)

        delta_a = 0.0 if is_braking else ((p_kw - ref_deploy_kw) * 1000.0) / (car_mass * v_ms)
        t_step = t_base * (v_ms / np.clip(v_ms + 0.5 * delta_a * t_base, 12.0, 100.0))
        self.total_time_s += t_step
        self.curr_lap_time += t_step
        self.speed_kmh = 0.7 * float(p["speed_mean"][i]) + 0.3 * np.clip(
            (50.0 / max(t_step, 0.15)) * 3.6, 45.0, 355.0
        )
        reward = ((float(p["t_ref"][i]) + fuel_delta_t) - t_step) * 10.0 - (
            RL_DEPLETED_PENALTY if depleted else 0.0
        )

        self.sector += 1
        terminated = False
        if self.sector >= self.n_sectors:
            self.lap_times.append(self.curr_lap_time)
            self.soc_by_lap.append(self.soc_mj)
            self.curr_lap_time = 0.0
            self.sector = 0
            self.harvested_mj = 0.0
            self.lap += 1
            self.fuel_kg = max(0.0, self.fuel_kg - self.fuel_burn_lap)
            if self.soc_mj < self.soc_target_mj:
                reward -= RL_FINISH_DEFICIT_PENALTY * (self.soc_target_mj - self.soc_mj)
            if self.lap >= self.n_laps:
                terminated = True

        return (
            self._get_obs(),
            float(reward),
            terminated,
            False,
            {
                "round": self.current_round,
                "total_time_s": self.total_time_s,
                "soc_mj": self.soc_mj,
                "lap_times": list(self.lap_times),
                "soc_by_lap": list(self.soc_by_lap),
                "depleted_steps": self.depleted_steps,
                "speed_kmh": self.speed_kmh,
                "p_kw": p_kw,
                "sector_idx": i,
            },
        )


def eval_mc_policy(env: MultiCircuit2026Env, model=None, fixed_action: float | None = None) -> dict:
    """Evalúa una política determinista (modelo SAC o acción fija) en un episodio completo.

    Args:
        env (MultiCircuit2026Env): Instancia del entorno multi-circuito.
        model (SAC | None, optional): Modelo SAC entrenado. Si es ``None``, se usa
            ``fixed_action``.
        fixed_action (float | None, optional): Acción continua constante en ``[-1, 1]``
            (p. ej. ``-1.0`` para Eco o ``1.0`` para Ataque).

    Returns:
        dict: Resumen de tiempos, batería, suavidad ``|Δp_kw|`` y trazas de la
            última vuelta listas para representación gráfica.
    """
    obs, _ = env.reset()
    done = False
    p_kw_steps = []
    speed_steps = []
    soc_steps = []
    info = {}

    while not done:
        if model is not None:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = np.array([float(fixed_action)], dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        p_kw_steps.append(float(info["p_kw"]))
        speed_steps.append(float(info["speed_kmh"]))
        soc_steps.append(float(info["soc_mj"]))

    n_sec = env.n_sectors
    p_arr = np.asarray(p_kw_steps, dtype=np.float32)
    smoothness = float(np.mean(np.abs(np.diff(p_arr)))) if len(p_arr) > 1 else 0.0
    lap_times = info.get("lap_times", [])
    soc_by_lap = info.get("soc_by_lap", [])
    dist_m = np.arange(n_sec, dtype=np.float32) * 50.0

    return {
        "mean_lap_s": float(np.mean(lap_times)),
        "total_time_s": float(info["total_time_s"]),
        "depleted_steps": int(info["depleted_steps"]),
        "soc_mean_mj": float(np.mean(soc_by_lap)),
        "soc_last_mj": float(soc_by_lap[-1]),
        "smoothness_kw": smoothness,
        "lap_times": lap_times,
        "soc_by_lap": soc_by_lap,
        "last_lap_dist_m": dist_m,
        "last_lap_speed_kmh": np.asarray(speed_steps[-n_sec:], dtype=np.float32),
        "last_lap_p_kw": np.asarray(p_kw_steps[-n_sec:], dtype=np.float32),
        "last_lap_soc_mj": np.asarray(soc_steps[-n_sec:], dtype=np.float32),
    }
