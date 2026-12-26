"""Punto de entrada principal de F1-2026-power-unit-ml.

Uso:
    python -m src.main
    python -m src.main --round 15
    python -m src.main --round 15 --algo sac
    python -m src.main --round 15 --algo ppo --flat-braking
"""

import argparse
import sys
from pathlib import Path

from gymnasium import spaces
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO, SAC, TD3
from stable_baselines3.common.noise import NormalActionNoise

# Permite ejecutar tanto `python -m src.main` como `python src/main.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CIRCUITS_2026,
    OUTPUT_IMG_DIR,
    RL_CONTINUOUS_TIMESTEPS,
    RL_DEFAULT_ALGO,
    RL_PROPORTIONAL_BRAKING,
    RL_SAC_DEFAULTS,
    RL_TD3_DEFAULTS,
    RL_TIMESTEPS,
    RL_TRAIN_LAPS,
)
from src.utils.rl_env import build_multilap_env, eval_policy, stochastic_stint_ci  # noqa: E402
from src.utils.surrogate import evaluate_piml, load_circuit_dataframe, load_piml_model  # noqa: E402


def ask_round_number() -> int:
    """Muestra los circuitos disponibles y solicita un número de ronda por consola.

    No recibe parámetros de entrada; valida que el valor introducido por el
    usuario sea un entero existente en ``CIRCUITS_2026``.

    Returns:
        int: Número de ronda seleccionado (entre 1 y 23).
    """
    print("\n=== F1 2026 Power Unit ML — Simulador de Mapa Motor (PIML + RL) ===")
    for rnd, (name, role, tier, fia_lim, p_cap, race_laps) in CIRCUITS_2026.items():
        print(
            f"  {rnd:2d} · {name:<26s} [{role:<9s} | {tier:<5s} | "
            f"{race_laps:2d}v | {fia_lim:.1f} MJ / {int(p_cap)} kW]"
        )
    while True:
        raw = input("\nElige el número de circuito (1-23): ").strip()
        if raw.isdigit() and int(raw) in CIRCUITS_2026:
            return int(raw)
        print("Número no válido. Introduce un entero entre 1 y 23.")


def plot_full_lap_validation(
    df_c: pd.DataFrame,
    env_1lap,
    model,
    ev_name: str,
    out_path: Path,
    algo_label: str = "SAC",
):
    """Genera y guarda la comparativa de vuelta completa REAL vs agente RL.

    Args:
        df_c (pd.DataFrame): DataFrame del circuito con telemetría por micro-sector
            (incluye ``SessionType``, ``micro_sector``, ``speed_mean`` y ``ax_mean``).
        env_1lap (gym.Env): Entorno Gymnasium de 1 vuelta sobre el que se evalúa la política
            (espacio discreto o continuo ``Box``).
        model (Any): Modelo RL entrenado con método ``predict`` para inferencia determinista.
        ev_name (str): Nombre del Gran Premio mostrado en los títulos de la gráfica.
        out_path (Path): Ruta del archivo PNG donde se guarda la figura.
        algo_label (str, optional): Etiqueta del algoritmo para títulos y leyendas.
            Por defecto ``"SAC"``.

    Returns:
        tuple[float, float]: Par ``(corr_v, corr_p)`` con las correlaciones de
            Pearson entre los perfiles reales y simulados de velocidad y potencia aparente.
    """
    race_real = df_c[df_c["SessionType"] == "R"].groupby("micro_sector", as_index=False).agg(
        v_real=("speed_mean", "median"),
        ax_real=("ax_mean", "median"),
    )
    race_real["p_aparente_real_kw"] = (818.0 * (race_real["v_real"] / 3.6) * race_real["ax_real"]) / 1000.0

    is_box = isinstance(env_1lap.action_space, spaces.Box)
    obs, _ = env_1lap.reset()
    done, rows_sim = False, []
    while not done:
        t_prev = env_1lap.total_time_s
        raw_act = model.predict(obs, deterministic=True)[0]
        act = (
            np.asarray(raw_act, dtype=np.float32).reshape(env_1lap.action_space.shape)
            if is_box
            else int(raw_act)
        )
        obs, _, done, _, info = env_1lap.step(act)
        t_step = env_1lap.total_time_s - t_prev
        rows_sim.append(
            {
                "micro_sector": info["micro_sector"],
                "v_agent": (50.0 / max(t_step, 0.15)) * 3.6,
                "v_sim": float(env_1lap.speed_kmh),
                "t_step": t_step,
                "p_kw_agent": info["p_kw"],
            }
        )

    sim_df = pd.DataFrame(rows_sim).iloc[:-2].copy()
    sim_df = sim_df[sim_df["t_step"] >= 0.48].reset_index(drop=True)
    v_ms = sim_df["v_agent"].to_numpy() / 3.6
    sim_df["ax_agent"] = np.diff(v_ms, prepend=v_ms[0]) / np.maximum(sim_df["t_step"].to_numpy(), 0.15)
    sim_df["p_aparente_agent_kw"] = (818.0 * v_ms * sim_df["ax_agent"]) / 1000.0

    full_lap = race_real.merge(sim_df, on="micro_sector", how="inner")
    corr_p = float(full_lap["p_aparente_real_kw"].corr(full_lap["p_aparente_agent_kw"]))
    corr_v = float(full_lap["v_real"].corr(full_lap["v_agent"]))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True, constrained_layout=True)
    ax1.plot(full_lap["micro_sector"], full_lap["p_aparente_real_kw"], color="#1f77b4", lw=2, label="P_aparente REAL (kW)")
    ax1.plot(full_lap["micro_sector"], full_lap["p_aparente_agent_kw"], color="#2ca02c", lw=1.7, alpha=0.85, label=f"P_aparente {algo_label} (kW)")
    ax1.plot(full_lap["micro_sector"], full_lap["p_kw_agent"], color="#ff7f0e", lw=1.4, ls="--", label=f"MGU-K {algo_label} (kW)")
    ax1.axhline(0, color="gray", ls=":", lw=1)
    ax1.set_ylabel("Potencia (kW)")
    ax1.set_title(f"{ev_name} — Potencia neta aparente REAL vs {algo_label} (corr={corr_p:.3f})")
    ax1.legend(loc="lower right", fontsize=9)
    ax1.grid(alpha=0.25)

    ax2.plot(full_lap["micro_sector"], full_lap["v_real"], color="#d62728", lw=2, label="Velocidad REAL (km/h)")
    ax2.plot(full_lap["micro_sector"], full_lap["v_agent"], color="#111111", lw=1.8, ls="--", label=f"Velocidad {algo_label} pura (50/t_step)")
    ax2.plot(full_lap["micro_sector"], full_lap["v_sim"], color="#1f77b4", lw=1.2, ls=":", alpha=0.8, label="Velocidad simulador (0.7/0.3)")
    ax2.axhline(290, color="gray", ls=":", lw=1, label="Umbral derating FIA (290 km/h)")
    ax2.set_xlabel("Micro-sector (50 m)")
    ax2.set_ylabel("Velocidad (km/h)")
    ax2.set_title(f"Perfil de velocidad REAL vs {algo_label} (corr={corr_v:.3f})")
    ax2.legend(loc="lower right", fontsize=9)
    ax2.grid(alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return corr_v, corr_p


def train_rl_agent(
    env_train,
    algo: str = RL_DEFAULT_ALGO,
    timesteps: int | None = None,
    seed: int = 42,
):
    """Instancia y entrena el agente RL seleccionado (SAC, TD3, PPO continuo o PPO discreto).

    Args:
        env_train (gym.Env): Entorno Gymnasium multi-vuelta de entrenamiento.
        algo (str, optional): Algoritmo RL: ``"sac"``, ``"td3"``, ``"ppo_cont"``
            o ``"ppo"``. Por defecto ``RL_DEFAULT_ALGO``.
        timesteps (int | None, optional): Pasos totales de entrenamiento. Si es
            ``None``, usa ``RL_TIMESTEPS`` para ``ppo`` y ``RL_CONTINUOUS_TIMESTEPS``
            para los algoritmos continuos.
        seed (int, optional): Semilla aleatoria de reproducibilidad. Por defecto ``42``.

    Returns:
        BaseAlgorithm: Modelo de Stable-Baselines3 ya entrenado.

    Raises:
        ValueError: Si ``algo`` no es uno de los algoritmos soportados.
    """
    algo_key = algo.lower()
    total_steps = timesteps if timesteps is not None else (
        RL_TIMESTEPS if algo_key == "ppo" else RL_CONTINUOUS_TIMESTEPS
    )

    if algo_key == "sac":
        cfg = RL_SAC_DEFAULTS
        lr_fn = lambda prog_rem: cfg["lr_end"] + (cfg["lr_start"] - cfg["lr_end"]) * prog_rem
        model = SAC(
            "MlpPolicy",
            env_train,
            learning_rate=lr_fn,
            buffer_size=max(60_000, total_steps),
            learning_starts=cfg["learning_starts"],
            batch_size=cfg["batch_size"],
            gamma=cfg["gamma"],
            tau=cfg["tau"],
            train_freq=(cfg["train_freq"], "step"),
            gradient_steps=cfg["gradient_steps"],
            ent_coef=cfg["ent_coef"],
            target_entropy=cfg["target_entropy"],
            policy_kwargs={"net_arch": list(cfg["net_arch"])},
            device="cpu",
            seed=seed,
            verbose=0,
        )
    elif algo_key == "td3":
        cfg = RL_TD3_DEFAULTS
        lr_fn = lambda prog_rem: cfg["lr_end"] + (cfg["lr_start"] - cfg["lr_end"]) * prog_rem
        model = TD3(
            "MlpPolicy",
            env_train,
            action_noise=NormalActionNoise(mean=np.zeros(1), sigma=cfg["action_noise_sigma"] * np.ones(1)),
            learning_rate=lr_fn,
            buffer_size=max(60_000, total_steps),
            learning_starts=cfg["learning_starts"],
            batch_size=cfg["batch_size"],
            gamma=cfg["gamma"],
            tau=cfg["tau"],
            train_freq=(cfg["train_freq"], "step"),
            gradient_steps=cfg["gradient_steps"],
            policy_delay=cfg["policy_delay"],
            target_policy_noise=cfg["target_policy_noise"],
            policy_kwargs={"net_arch": list(cfg["net_arch"])},
            device="cpu",
            seed=seed,
            verbose=0,
        )
    elif algo_key == "ppo_cont":
        model = PPO(
            "MlpPolicy",
            env_train,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            gamma=0.995,
            ent_coef=0.005,
            policy_kwargs={"net_arch": [256, 256]},
            device="cpu",
            seed=seed,
            verbose=0,
        )
    elif algo_key == "ppo":
        model = PPO(
            "MlpPolicy",
            env_train,
            learning_rate=3e-4,
            n_steps=512,
            batch_size=64,
            gamma=0.99,
            ent_coef=0.01,
            seed=seed,
            verbose=0,
        )
    else:
        raise ValueError(f"Algoritmo no soportado: {algo!r}. Usa 'sac', 'td3', 'ppo_cont' o 'ppo'.")

    model.learn(total_timesteps=total_steps)
    return model


def run_circuit(
    round_num: int,
    algo: str = RL_DEFAULT_ALGO,
    timesteps: int | None = None,
    proportional_braking: bool | None = None,
    n_laps: int | None = None,
    save_plot: bool = True,
):
    """Ejecuta el pipeline completo PIML + RL para una ronda del calendario 2026.

    Carga el modelo sustituto PIML y los datos del circuito, evalúa su precisión,
    entrena el agente RL elegido en stints de ``RL_TRAIN_LAPS`` vueltas, compara
    su rendimiento en carrera de ``n_laps`` vueltas (por defecto, la distancia
    oficial FIA del GP) frente a las políticas *Eco* y *Equilibrado* e imprime
    el resumen por consola.

    Args:
        round_num (int): Número de ronda del catálogo ``CIRCUITS_2026`` (1-23).
        algo (str, optional): Algoritmo RL (``"sac"``, ``"td3"``, ``"ppo_cont"``
            o ``"ppo"``). Por defecto ``RL_DEFAULT_ALGO``.
        timesteps (int | None, optional): Pasos totales de entrenamiento. Si es
            ``None``, usa ``RL_TIMESTEPS`` para ``ppo`` y ``RL_CONTINUOUS_TIMESTEPS``
            para los algoritmos continuos.
        proportional_braking (bool | None, optional): Activa frenada regenerativa
            proporcional (*trail braking*). Si es ``None``, usa ``False`` para
            ``ppo`` discreto y ``RL_PROPORTIONAL_BRAKING`` para control continuo.
        n_laps (int | None, optional): Número de vueltas de la carrera simulada.
            Si es ``None``, usa la distancia oficial FIA del circuito en
            ``CIRCUITS_2026``.
        save_plot (bool, optional): Si es ``True``, guarda la gráfica de
            validación de vuelta completa en ``OUTPUT_IMG_DIR``. Por defecto ``True``.

    Examples:
        >>> run_circuit(round_num=15, algo="sac", timesteps=60_000, save_plot=False)  # doctest: +SKIP
    """
    algo_key = algo.lower()
    algo_label = algo_key.upper()
    action_mode = "discrete" if algo_key == "ppo" else "continuous"
    total_steps = timesteps if timesteps is not None else (
        RL_TIMESTEPS if algo_key == "ppo" else RL_CONTINUOUS_TIMESTEPS
    )
    prop_brake = (
        proportional_braking
        if proportional_braking is not None
        else (False if action_mode == "discrete" else RL_PROPORTIONAL_BRAKING)
    )

    ev_name, role, tier, fia_lim, p_cap, official_laps = CIRCUITS_2026[round_num]
    race_laps_sim = int(n_laps) if n_laps is not None else int(official_laps)
    print(
        f"\n>>> Circuito seleccionado: R{round_num:02d} — {ev_name} "
        f"({role} · {tier} · {race_laps_sim}v · {fia_lim} MJ / {int(p_cap)} kW)"
    )

    surrogate_piml, model_path = load_piml_model()
    print(f"Modelo PIML cargado: {model_path}")

    df_raw = load_circuit_dataframe(round_num)
    df_c, m = evaluate_piml(df_raw, surrogate_piml)
    print(
        f"[Gemelo PIML] {m['n_sectors']:,} tramos ({m['n_laps']} vueltas) -> "
        f"R²={m['r2_sector']:.4f} | RMSE={m['rmse_sector_s']:.4f} s | "
        f"MAE vuelta={m['mae_lap_s']:.3f} s ({m['lap_err_pct']:.2f} %)"
    )

    print(
        f"[RL {algo_label}] Entrenando agente ({total_steps:,} pasos, modo={action_mode}, "
        f"prop_brake={prop_brake}, stints de {RL_TRAIN_LAPS}v)..."
    )
    env_train = build_multilap_env(
        df_c,
        surrogate_piml,
        max_harvest_mj=fia_lim,
        max_power_kw=p_cap,
        n_laps=RL_TRAIN_LAPS,
        race_laps=official_laps,
        randomize_fuel=True,
        action_mode=action_mode,
        proportional_braking=prop_brake,
    )
    agent = train_rl_agent(env_train, algo=algo_key, timesteps=total_steps, seed=42)

    env_race = build_multilap_env(
        df_c,
        surrogate_piml,
        max_harvest_mj=fia_lim,
        max_power_kw=p_cap,
        n_laps=race_laps_sim,
        race_laps=official_laps,
        action_mode=action_mode,
        proportional_braking=prop_brake,
    )
    eco_act = 0 if action_mode == "discrete" else np.array([-1.0], dtype=np.float32)
    bal_act = 1 if action_mode == "discrete" else np.array([0.5], dtype=np.float32)
    res_eco = eval_policy(env_race, lambda _: eco_act)
    res_bal = eval_policy(env_race, lambda _: bal_act)
    res_agent = eval_policy(env_race, lambda obs: agent.predict(obs, deterministic=True)[0])

    eco_m, eco_lo, eco_hi = stochastic_stint_ci(res_eco["lap_times"])
    ag_m, ag_lo, ag_hi = stochastic_stint_ci(res_agent["lap_times"])
    gain_lap = (ag_m - eco_m) / race_laps_sim
    acts = np.array(res_agent["actions"])

    print(f"\n=== RESULTADO CARRERA {race_laps_sim} VUELTAS (IC 95 %, 200 sims) ===")
    print(f"  Eco {race_laps_sim}v : {eco_m:.1f} s [{eco_lo:.1f}, {eco_hi:.1f}]")
    print(f"  {algo_label:<4s}{race_laps_sim}v : {ag_m:.1f} s [{ag_lo:.1f}, {ag_hi:.1f}] -> {ag_m / race_laps_sim:.2f} s/vuelta")
    print(f"  Ganancia: {gain_lap:+.2f} s/vuelta ({ag_m - eco_m:+.1f} s en {race_laps_sim}v)")
    print(
        f"  Batería : SoC medio {np.mean(res_agent['soc_by_lap']):.2f} MJ | "
        f"V{race_laps_sim} {res_agent['soc_by_lap'][-1]:.2f} MJ | "
        f"Sin bat. {algo_label}={res_agent['depleted_steps']} vs Bal={res_bal['depleted_steps']}"
    )
    if action_mode == "discrete":
        m0, m1, m2 = (acts == 0).mean() * 100, (acts == 1).mean() * 100, (acts == 2).mean() * 100
        print(f"  Modos   : {m0:.0f}% Ahorro / {m1:.0f}% Equilibrado / {m2:.0f}% Ataque")
    else:
        print(
            f"  Control : acción media {acts.mean():+.2f} (p10={np.percentile(acts, 10):+.2f}, "
            f"p90={np.percentile(acts, 90):+.2f}) | suavidad |Δp_kw|={res_agent['smoothness_kw']:.1f} kW"
        )

    if save_plot:
        env_1lap = build_multilap_env(
            df_c,
            surrogate_piml,
            max_harvest_mj=fia_lim,
            max_power_kw=p_cap,
            n_laps=1,
            race_laps=official_laps,
            action_mode=action_mode,
            proportional_braking=prop_brake,
        )
        suffix = "" if algo_key == "ppo" else f"_{algo_key}"
        out_img = OUTPUT_IMG_DIR / f"sim_round_{round_num:02d}{suffix}_lap.png"
        corr_v, corr_p = plot_full_lap_validation(df_c, env_1lap, agent, ev_name, out_img, algo_label=algo_label)
        print(f"  Vuelta completa (100 % pura): corr_v={corr_v:.3f} | corr_p={corr_p:.3f} -> {out_img}")


def main():
    """Punto de entrada CLI del simulador de mapa motor F1 2026.

    Parsea los argumentos de línea de comandos (``--round``, ``--algo``,
    ``--timesteps``, ``--flat-braking`` y ``--no-plot``), solicita la ronda
    interactivamente si no se proporciona una válida y lanza ``run_circuit``.
    """
    parser = argparse.ArgumentParser(description="Simulador de Mapa Motor F1 2026 (PIML + RL)")
    parser.add_argument("--round", type=int, default=None, help="Número de ronda del calendario 2026 (1-23)")
    parser.add_argument(
        "--algo",
        type=str,
        choices=["sac", "td3", "ppo_cont", "ppo"],
        default=RL_DEFAULT_ALGO,
        help=f"Algoritmo RL (por defecto: {RL_DEFAULT_ALGO})",
    )
    parser.add_argument(
        "--timesteps",
        type=int,
        default=None,
        help=f"Pasos de entrenamiento (por defecto: {RL_CONTINUOUS_TIMESTEPS} continuo / {RL_TIMESTEPS} ppo)",
    )
    parser.add_argument(
        "--flat-braking",
        action="store_true",
        help="Desactivar frenada regenerativa proporcional y usar -350 kW planos",
    )
    parser.add_argument(
        "--laps",
        type=int,
        default=None,
        help="Número de vueltas de carrera (por defecto: vueltas oficiales FIA del GP)",
    )
    parser.add_argument("--no-plot", action="store_true", help="No guardar la gráfica de vuelta completa")
    args = parser.parse_args()

    rnd = args.round if args.round in CIRCUITS_2026 else ask_round_number()
    prop_brake = False if args.flat_braking else None
    run_circuit(
        rnd,
        algo=args.algo,
        timesteps=args.timesteps,
        proportional_braking=prop_brake,
        n_laps=args.laps,
        save_plot=not args.no_plot,
    )


if __name__ == "__main__":
    main()
