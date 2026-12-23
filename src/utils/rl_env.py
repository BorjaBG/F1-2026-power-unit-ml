"""Entorno Gymnasium multi-vuelta FIA 2026 (`MultiLapCircuit2026Env`) y utilidades RL."""

import warnings

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

from src.config import (
    BRAKE_HARVEST_KW,
    CIRCUITS_2026,
    EMPTY_CAR_WEIGHT_KG,
    FEAT_PIML,
    FUEL_BURN_LAP_KG,
    FUEL_START_KG,
    FUEL_TIME_PENALTY_S_PER_KG,
    RL_DEPLETED_PENALTY,
    RL_FINISH_DEFICIT_PENALTY,
    SOC_INIT_MJ,
    SOC_MAX_MJ,
    SOC_TARGET_MJ,
    SUPER_CLIPPING_KW,
    SUPER_CLIPPING_SPEED_KMH,
)
from src.utils.geometry import mguk_limit_vec
from src.utils.surrogate import build_piml_lookup_table


def build_multilap_env(
    df_circuit: pd.DataFrame,
    piml_model,
    max_harvest_mj: float = 8.5,
    max_power_kw: float = 350.0,
    n_laps: int = 5,
    fuel_start_kg: float = FUEL_START_KG,
    fuel_burn_lap: float | None = None,
    race_laps: int | None = None,
    randomize_fuel: bool = False,
    action_mode: str = "discrete",
    proportional_braking: bool = False,
):
    """Construye el entorno Gymnasium multi-vuelta FIA 2026 con el gemelo PIML causal.

    Precalcula la tabla de tiempos de sector sobre una malla de velocidades
    (50–350 km/h) usando ``piml_model`` e instancia un entorno con espacio de
    acción discreto ``Discrete(3)`` o continuo ``Box([-1, 1])``.

    Args:
        df_circuit (pd.DataFrame): DataFrame del circuito con telemetría y
            features preparadas por micro-sector.
        piml_model: Modelo sustituto LightGBM entrenado con método ``predict``.
        max_harvest_mj (float, optional): Límite reglamentario FIA de recuperación
            eléctrica por vuelta en MJ. Por defecto ``8.5``.
        max_power_kw (float, optional): Tope máximo de potencia del MGU-K en kW.
            Por defecto ``350.0``.
        n_laps (int, optional): Número de vueltas por episodio. Por defecto ``5``.
        fuel_start_kg (float, optional): Carga inicial de combustible en kg cuando
            ``randomize_fuel`` es ``False``. Por defecto ``FUEL_START_KG``.
        fuel_burn_lap (float | None, optional): Consumo de combustible por vuelta en kg.
            Si es ``None``, se calcula como ``fuel_start_kg / race_laps`` usando
            ``race_laps`` (o la ronda de ``df_circuit`` en ``CIRCUITS_2026``), con
            respaldo en ``FUEL_BURN_LAP_KG``. Por defecto ``None``.
        race_laps (int | None, optional): Número oficial de vueltas del GP para
            escalar el consumo de combustible. Por defecto ``None``.
        randomize_fuel (bool, optional): Si es ``True``, inicializa el combustible
            de forma aleatoria en ``[10, 100]`` kg en cada reinicio. Por defecto ``False``.
        action_mode (str, optional): Espacio de acciones: ``"discrete"`` para
            ``Discrete(3)`` o ``"continuous"`` para ``Box([-1, 1])``. Por defecto
            ``"discrete"``.
        proportional_braking (bool, optional): Si es ``True``, escala la frenada
            regenerativa según ``brake_pct`` y la potencia cinética disponible
            (*trail braking*); si es ``False``, aplica ``BRAKE_HARVEST_KW`` planos.
            Por defecto ``False``.

    Returns:
        gym.Env: Instancia configurada de ``MultiLapCircuit2026Env``.

    Raises:
        ValueError: Si ``action_mode`` no es ``"discrete"`` ni ``"continuous"``.
    """
    if action_mode not in ("discrete", "continuous"):
        raise ValueError(f"action_mode no soportado: {action_mode!r}. Usa 'discrete' o 'continuous'.")

    if fuel_burn_lap is not None:
        resolved_fuel_burn = float(fuel_burn_lap)
    else:
        resolved_race_laps = int(race_laps) if race_laps is not None else 0
        if resolved_race_laps <= 0 and "Round" in df_circuit.columns and not df_circuit.empty:
            rnd_val = int(df_circuit["Round"].iloc[0])
            entry = CIRCUITS_2026.get(rnd_val)
            if entry is not None:
                resolved_race_laps = int(entry[5])
        resolved_fuel_burn = (
            float(fuel_start_kg) / resolved_race_laps if resolved_race_laps > 0 else float(FUEL_BURN_LAP_KG)
        )

    lookup = build_piml_lookup_table(df_circuit, piml_model)
    sec_stats = lookup["sec_stats"]
    n_sec = len(sec_stats)
    speed_grid = lookup["speed_grid"]
    preds = lookup["preds"]
    t_ref = lookup["t_ref"]

    class MultiLapCircuit2026Env(gym.Env):
        """Entorno Gymnasium de gestión energética MGU-K multi-vuelta (FIA 2026)."""

        def __init__(self):
            """Inicializa parámetros físicos, límites FIA y espacios de acción/observación."""
            super().__init__()
            self.n_sectors = n_sec
            self.n_laps = n_laps
            self.empty_weight_kg = EMPTY_CAR_WEIGHT_KG
            self.fuel_start_kg = fuel_start_kg
            self.fuel_burn_lap = resolved_fuel_burn
            self.randomize_fuel = randomize_fuel
            self.action_mode = action_mode
            self.proportional_braking = proportional_braking
            self.soc_max_mj = SOC_MAX_MJ
            self.soc_init_mj = SOC_INIT_MJ
            self.soc_target_mj = SOC_TARGET_MJ
            self.max_harvest_lap_mj = max_harvest_mj
            self.max_power_kw = max_power_kw
            self.micro_sectors = sec_stats["micro_sector"].to_numpy(dtype=int)
            self.action_space = (
                spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
                if action_mode == "continuous"
                else spaces.Discrete(3)
            )
            self.observation_space = spaces.Box(low=-1.0, high=2.0, shape=(9,), dtype=np.float32)

        def _get_obs(self):
            """Construye el vector de observación normalizado del micro-sector actual.

            Returns:
                np.ndarray: Vector ``float32`` de 9 componentes con posición relativa,
                    velocidad, SoC, energía recuperada, curvatura actual y futura,
                    acelerador, indicador de frenada y combustible.
            """
            i = min(self.sector, self.n_sectors - 1)
            return np.array(
                [
                    float(sec_stats.loc[i, "rel_dist"]),
                    self.speed_kmh / 350.0,
                    self.soc_mj / self.soc_max_mj,
                    self.harvested_mj / self.max_harvest_lap_mj,
                    float(sec_stats.loc[i, "curvature"]) * 20.0,
                    float(sec_stats.loc[i, "curvature_ahead"]) * 20.0,
                    float(sec_stats.loc[i, "throttle_mean"]) / 100.0,
                    1.0 if sec_stats.loc[i, "brake_pct"] > 0.25 else 0.0,
                    self.fuel_kg / 110.0,
                ],
                dtype=np.float32,
            )

        def reset(self, seed=None, options=None):
            """Reinicia el estado del entorno al inicio de un nuevo episodio.

            Args:
                seed (int | None, optional): Semilla aleatoria de Gymnasium.
                options (dict | None, optional): Opciones adicionales de reinicio.

            Returns:
                tuple[np.ndarray, dict]: Observación inicial y diccionario de metadatos vacío.
            """
            super().reset(seed=seed)
            self.sector = 0
            self.lap = 0
            self.soc_mj = self.soc_init_mj
            self.harvested_mj = 0.0
            self.fuel_kg = (
                float(self.np_random.uniform(10.0, 100.0)) if self.randomize_fuel else self.fuel_start_kg
            )
            self.speed_kmh = float(sec_stats.loc[0, "speed_mean"])
            self.total_time_s = 0.0
            self.curr_lap_time = 0.0
            self.depleted_steps = 0
            self.lap_times = []
            self.soc_by_lap = []
            return self._get_obs(), {}

        def step(self, action):
            """Avanza la simulación un micro-sector aplicando el modo motor elegido.

            Args:
                action (int | np.ndarray): Acción discreta (``0`` Ahorro,
                    ``1`` Equilibrado, ``2`` Ataque) o continua en ``[-1, 1]``
                    según ``self.action_mode``.

            Returns:
                tuple[np.ndarray, float, bool, bool, dict]: Tupla estándar de
                    Gymnasium ``(obs, reward, terminated, truncated, info)``, donde
                    ``info`` incluye tiempos, SoC, potencia aplicada ``p_kw`` y
                    referencia del micro-sector.
            """
            sector_now = self.sector
            row = sec_stats.loc[self.sector]
            fuel_delta_t = ((self.fuel_kg - 50.0) * FUEL_TIME_PENALTY_S_PER_KG) / self.n_sectors
            t_base = max(0.12, float(np.interp(self.speed_kmh, speed_grid, preds[self.sector])) + fuel_delta_t)
            v_ms = max(self.speed_kmh / 3.6, 12.0)
            p_max_kw = min(float(mguk_limit_vec(self.speed_kmh)), self.max_power_kw)
            car_mass = self.empty_weight_kg + self.fuel_kg
            is_braking = row["brake_pct"] > 0.25
            is_full_gas = row["throttle_mean"] >= 70.0
            ref_deploy_kw = 0.50 * p_max_kw if is_full_gas else 0.0
            depleted = False

            if is_braking:
                if self.proportional_braking:
                    p_kin_brake_kw = (car_mass * v_ms * max(0.0, -float(row["ax_mean"]))) / 1000.0
                    p_avail_kw = min(abs(BRAKE_HARVEST_KW) * float(row["brake_pct"]), 0.40 * p_kin_brake_kw)
                    p_kw = -min(abs(BRAKE_HARVEST_KW), p_avail_kw)
                else:
                    p_kw = BRAKE_HARVEST_KW
            elif self.action_mode == "continuous":
                a = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0], -1.0, 1.0))
                if not is_full_gas:
                    p_kw = 0.15 * p_max_kw * max(0.0, (a - 0.5) * 2.0)
                elif a >= 0.0:
                    p_kw = a * p_max_kw
                else:
                    p_kw = (-a) * SUPER_CLIPPING_KW if self.speed_kmh > SUPER_CLIPPING_SPEED_KMH else 0.0
            elif not is_full_gas:
                p_kw = 0.15 * p_max_kw if action == 2 else 0.0
            else:
                if action == 0:
                    p_kw = SUPER_CLIPPING_KW if self.speed_kmh > SUPER_CLIPPING_SPEED_KMH else 0.0
                elif action == 1:
                    p_kw = 0.50 * p_max_kw
                else:
                    p_kw = p_max_kw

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
            self.speed_kmh = 0.7 * float(row["speed_mean"]) + 0.3 * np.clip(
                (50.0 / max(t_step, 0.15)) * 3.6, 45.0, 355.0
            )
            reward = ((t_ref[self.sector] + fuel_delta_t) - t_step) * 10.0 - (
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
                    "total_time_s": self.total_time_s,
                    "soc_mj": self.soc_mj,
                    "lap_times": list(self.lap_times),
                    "soc_by_lap": list(self.soc_by_lap),
                    "p_kw": float(p_kw),
                    "sector_idx": sector_now,
                    "micro_sector": int(self.micro_sectors[sector_now]),
                },
            )

    return MultiLapCircuit2026Env()


def stochastic_stint_ci(lap_times, n_sims: int = 200, seed: int = 42) -> tuple[float, float, float]:
    """Estima el tiempo total de stint e intervalo de confianza al 95 % con ruido Monte Carlo.

    Aplica ruido estocástico estilo F1Strategist por vuelta: ``N(0, 0.3 s)``,
    más un 3 % de probabilidad de error (``+1.5 s``) y un 1 % de vuelta rápida
    (``-0.5 s``).

    Args:
        lap_times (Sequence[float] | np.ndarray): Tiempos base de cada vuelta en segundos.
        n_sims (int, optional): Número de simulaciones Monte Carlo. Por defecto ``200``.
        seed (int, optional): Semilla del generador aleatorio. Por defecto ``42``.

    Returns:
        tuple[float, float, float]: Tupla ``(media, p2_5, p97_5)`` del tiempo total
            del stint en segundos.

    Examples:
        mean_s, lo_s, hi_s = stochastic_stint_ci([90.0] * 5, n_sims=100, seed=42)
        lo_s < mean_s < hi_s
        True
    """
    rng = np.random.default_rng(seed)
    base = np.asarray(lap_times, dtype=float)
    sims = []
    for _ in range(n_sims):
        u = rng.random(len(base))
        extra = np.where(u < 0.03, 1.5, np.where(u > 0.99, -0.5, 0.0))
        sims.append(float((base + rng.normal(0.0, 0.3, len(base)) + extra).sum()))
    return float(np.mean(sims)), float(np.percentile(sims, 2.5)), float(np.percentile(sims, 97.5))


def eval_policy(
    env,
    policy_fn=None,
    model=None,
    fixed_action: float | int | None = None,
) -> dict:
    """Evalúa una política discreta o continua sobre un episodio completo.

    Admite tres formas de especificar la política (por prioridad): una función
    ``policy_fn(obs)``, un ``model`` con método ``predict(obs, deterministic=True)``
    o una acción constante ``fixed_action``.

    Args:
        env (gym.Env): Entorno Gymnasium multi-vuelta a evaluar (``Discrete`` o ``Box``).
        policy_fn (Callable | None, optional): Función que recibe una observación y
            devuelve la acción a ejecutar. Por defecto ``None``.
        model (Any | None, optional): Modelo RL (SB3 o ``NumpySACActor``) con método
            ``predict``. Por defecto ``None``.
        fixed_action (float | int | None, optional): Acción constante (p. ej. ``-1.0``
            para Eco o ``1.0`` para Ataque). Por defecto ``None``.

    Returns:
        dict: Diccionario unificado con ``total_time_s``, ``mean_lap_s``, ``lap_times``,
            ``soc_by_lap``, ``soc_mean_mj``, ``soc_last_mj``, ``depleted_steps``,
            ``actions``, ``p_kw_steps``, ``smoothness_kw`` y trazas de la última vuelta
            (``last_lap_dist_m``, ``last_lap_speed_kmh``, ``last_lap_p_kw``,
            ``last_lap_soc_mj``).

    Raises:
        ValueError: Si no se proporciona ninguno de ``policy_fn``, ``model`` o
            ``fixed_action``.

    Examples:
        >>> res_eco = eval_policy(env_race, lambda _: 0)  # doctest: +SKIP
    """
    if policy_fn is None and model is None and fixed_action is None:
        raise ValueError("Debes indicar al menos uno de: policy_fn, model o fixed_action.")

    obs, _ = env.reset()
    done = False
    is_box = isinstance(env.action_space, spaces.Box)
    actions, p_kw_steps, speed_steps, soc_steps = [], [], [], []
    info = {}
    while not done:
        if policy_fn is not None:
            raw_act = policy_fn(obs)
        elif model is not None:
            raw_act, _ = model.predict(obs, deterministic=True)
        else:
            raw_act = fixed_action

        if is_box:
            act = np.asarray(raw_act, dtype=np.float32).reshape(env.action_space.shape)
            actions.append(float(act[0]))
        else:
            act = int(raw_act)
            actions.append(act)

        obs, _, terminated, truncated, info = env.step(act)
        done = bool(terminated or truncated)
        p_kw_steps.append(float(info["p_kw"]))
        speed_steps.append(float(info.get("speed_kmh", getattr(env, "speed_kmh", 0.0))))
        soc_steps.append(float(info.get("soc_mj", getattr(env, "soc_mj", 0.0))))

    n_sec = int(getattr(env, "n_sectors", len(p_kw_steps)))
    p_arr = np.asarray(p_kw_steps, dtype=np.float32)
    lap_times = info.get("lap_times", [])
    soc_by_lap = info.get("soc_by_lap", [])
    return {
        "total_time_s": float(info["total_time_s"]),
        "mean_lap_s": float(np.mean(lap_times)) if lap_times else 0.0,
        "lap_times": lap_times,
        "soc_by_lap": soc_by_lap,
        "soc_mean_mj": float(np.mean(soc_by_lap)) if soc_by_lap else 0.0,
        "soc_last_mj": float(soc_by_lap[-1]) if soc_by_lap else 0.0,
        "depleted_steps": int(info.get("depleted_steps", getattr(env, "depleted_steps", 0))),
        "actions": actions,
        "p_kw_steps": p_kw_steps,
        "smoothness_kw": float(np.mean(np.abs(np.diff(p_arr)))) if len(p_arr) > 1 else 0.0,
        "last_lap_dist_m": np.arange(n_sec, dtype=np.float32) * 50.0,
        "last_lap_speed_kmh": np.asarray(speed_steps[-n_sec:], dtype=np.float32),
        "last_lap_p_kw": np.asarray(p_kw_steps[-n_sec:], dtype=np.float32),
        "last_lap_soc_mj": np.asarray(soc_steps[-n_sec:], dtype=np.float32),
    }
