"""Aplicación interactiva Streamlit del simulador F1 2026 (PIML + RL Multi-Circuito)."""

import json
import os

# Evita conflictos de hilos OpenMP entre PyTorch y LightGBM en contenedores Linux
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

from src.config import (
    CIRCUITS_2026,
    SOC_INIT_MJ,
    SOC_MAX_MJ,
    SOC_TARGET_MJ,
    SRC_DATA_DIR,
    TRAIN_ROUNDS,
)
from src.utils.multicircuit_rl import (
    MultiCircuit2026Env,
    build_circuit_pack,
    load_multicircuit_model,
)
from src.utils.pu_widget import build_pu_animation_html
from src.utils.rl_env import eval_policy
from src.utils.surrogate import load_circuit_dataframe, load_piml_model

# 1. Configuración general de la página (siempre debe ser la primera llamada a st.*)
st.set_page_config(
    page_title="F1 2026 Power Unit — Simulador PIML + RL",
    page_icon="🏎️",
    layout="wide",
)

# Paleta oficial de la presentación (Pit-Wall HUD F1 2026)
COLORS = {
    "bg_dark": "#0b0f17",
    "bg_panel": "#121826",
    "bg_card": "#161e2e",
    "border": "rgba(255, 255, 255, 0.08)",
    "text_main": "#f1f5f9",
    "text_muted": "#94a3b8",
    "f1_red": "#e10600",
    "ers_green": "#00e676",
    "tele_cyan": "#38bdf8",
    "warn_amber": "#f59e0b",
}

st.markdown(
    f"""
    <style>
      .stApp {{
        background-color: {COLORS['bg_dark']};
        background-image:
          radial-gradient(circle at 12% 15%, rgba(225, 6, 0, 0.08), transparent 36%),
          radial-gradient(circle at 88% 85%, rgba(0, 230, 118, 0.06), transparent 38%),
          linear-gradient(rgba(255, 255, 255, 0.018) 1px, transparent 1px),
          linear-gradient(90deg, rgba(255, 255, 255, 0.018) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 48px 48px, 48px 48px;
      }}
      section[data-testid="stSidebar"] {{
        background-color: {COLORS['bg_panel']};
        border-right: 1px solid {COLORS['border']};
      }}
      .block-container {{
        padding-top: 2.6rem !important;
      }}
      .app-topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        padding: 16px 24px;
        margin-bottom: 26px;
        background: linear-gradient(90deg, rgba(225, 6, 0, 0.20) 0%, rgba(18, 24, 38, 0.96) 38%, rgba(18, 24, 38, 0.96) 100%);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-bottom: 3px solid {COLORS['f1_red']};
        border-radius: 10px;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
      }}
      .app-topbar-brand {{
        display: flex;
        align-items: center;
        gap: 14px;
      }}
      .app-topbar-title {{
        font-size: 1.95rem;
        font-weight: 900;
        color: #ffffff;
        letter-spacing: 0.04em;
        line-height: 1.1;
      }}
      .app-topbar-tag {{
        font-family: "Consolas", "Courier New", monospace;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {COLORS['text_muted']};
        background: rgba(11, 15, 23, 0.75);
        border: 1px solid rgba(255, 255, 255, 0.10);
        padding: 6px 12px;
        border-radius: 6px;
      }}
      .hud-header {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        padding: 15px 22px;
        margin-bottom: 14px;
        background: rgba(18, 24, 38, 0.85);
        border: 1px solid {COLORS['border']};
        border-left: 4px solid {COLORS['tele_cyan']};
        border-radius: 10px;
      }}
      .hud-brand {{
        display: flex;
        align-items: center;
        gap: 12px;
      }}
      .f1-pill {{
        background: {COLORS['f1_red']};
        color: #ffffff;
        padding: 6px 13px;
        border-radius: 5px;
        font-style: italic;
        font-weight: 900;
        letter-spacing: 0.08em;
        font-size: 1.05rem;
        box-shadow: 0 0 14px rgba(225, 6, 0, 0.45);
      }}
      .gp-pill {{
        background: rgba(56, 189, 248, 0.16);
        color: {COLORS['tele_cyan']};
        border: 1px solid rgba(56, 189, 248, 0.40);
        padding: 4px 10px;
        border-radius: 5px;
        font-family: "Consolas", "Courier New", monospace;
        font-weight: 800;
        font-size: 0.90rem;
      }}
      .hud-title {{
        font-size: 1.60rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: 0.01em;
        line-height: 1.15;
      }}
      .hud-sub {{
        font-size: 0.88rem;
        color: {COLORS['text_muted']};
        margin-top: 4px;
      }}
      .hud-badge {{
        display: flex;
        align-items: center;
        gap: 10px;
        font-family: "Consolas", "Courier New", monospace;
        font-size: 0.84rem;
        font-weight: 700;
        color: {COLORS['ers_green']};
        background: {COLORS['bg_dark']};
        border: 1px solid {COLORS['border']};
        padding: 8px 14px;
        border-radius: 6px;
      }}
      .ers-track {{
        position: relative;
        width: 118px;
        height: 11px;
        background: rgba(255, 255, 255, 0.08);
        border-radius: 6px;
        overflow: hidden;
      }}
      @keyframes ersPulse {{
        0%, 100% {{ filter: brightness(1.0); }}
        50% {{ filter: brightness(1.32); }}
      }}
      .ers-fill {{
        height: 100%;
        border-radius: 6px;
        animation: ersPulse 2.2s ease-in-out infinite;
        transition: width 0.35s ease;
      }}
      div[data-testid="stMetric"] {{
        background: {COLORS['bg_card']};
        border: 1px solid {COLORS['border']};
        border-top: 2px solid rgba(56, 189, 248, 0.45);
        border-radius: 10px;
        padding: 11px 15px;
      }}
      div[data-testid="stMetricLabel"] p {{
        font-size: 0.80rem !important;
        color: {COLORS['text_muted']} !important;
      }}
      div[data-testid="stMetricValue"] {{
        font-family: "Consolas", "Courier New", monospace;
        font-size: 1.48rem !important;
        color: {COLORS['text_main']};
      }}
      div[data-testid="stMetricDelta"] {{
        font-size: 0.78rem !important;
      }}
      button[data-baseweb="tab"] {{
        font-weight: 600;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


# 2. Caché de recursos: Streamlit re-ejecuta este script de arriba abajo cada vez
#    que el usuario toca un slider. Con @st.cache_resource los modelos y circuitos
#    se cargan una sola vez en memoria RAM y las simulaciones tardan < 1 segundo.
@st.cache_resource(show_spinner="Cargando Gemelo Digital PIML y agente SAC...")
def get_models():
    """Carga y cachea el modelo PIML y el agente SAC generalista en memoria.

    Utiliza ``@st.cache_resource`` para evitar recargar los modelos desde disco
    en cada interacción del usuario con los controles de Streamlit.

    Returns:
        tuple[Any, str, Any, str]: Tupla ``(piml_model, piml_name, sac_model, sac_name)``
            con las instancias cargadas y los nombres de archivo correspondientes.
    """
    piml_model, piml_path = load_piml_model()
    sac_model, sac_path = load_multicircuit_model()
    return piml_model, piml_path.name, sac_model, sac_path.name


@st.cache_resource(max_entries=6, show_spinner="Preparando telemetría y lookup PIML del circuito...")
def get_circuit_pack(round_num: int, _cache_ver: int = 3):
    """Carga y cachea el paquete precomputado de un Gran Premio concreto.

    Args:
        round_num (int): Número de ronda del calendario F1 2026 (1 a 23).
        _cache_ver (int, optional): Versión interna de caché para invalidar
            paquetes previos cuando cambia la estructura del ``pack``. Por defecto ``3``.

    Returns:
        dict: Paquete precomputado del circuito con telemetría agregada, tabla
            lookup PIML, arrays de lookahead y metadatos FIA (incluido ``race_laps``).
    """
    piml_model, _, _, _ = get_models()
    df_round = load_circuit_dataframe(round_num, prepare_features=True, auto_download=True)
    return build_circuit_pack(df_round, round_num, piml_model)


@st.cache_resource
def get_circuit_maps() -> dict:
    """Carga y cachea las coordenadas (X, Y) reales de los 23 circuitos 2026.

    Lee el archivo ``src/data/circuit_maps_2026.json`` extraído offline desde
    FastF1 para representar el trazado en la animación en vivo sin requerir
    conexión externa en tiempo de ejecución.

    Returns:
        dict: Diccionario indexado por ronda en texto (``"1"`` a ``"23"``) con
            las coordenadas normalizadas del trazado, o ``{}`` si el archivo no existe.
    """
    maps_path = SRC_DATA_DIR / "circuit_maps_2026.json"
    if maps_path.exists():
        return json.loads(maps_path.read_text(encoding="utf-8"))
    return {}


# 3. Modal global "Sobre el proyecto" (fuera de las pestañas de simulación)
@st.dialog("Sobre el proyecto — F1 2026 Power Unit ML", width="large")
def show_about_dialog():
    """Muestra la arquitectura y métricas validadas del proyecto en una ventana modal.

    Renderiza el resumen técnico en dos columnas (Gemelo Digital PIML, Control
    Continuo SAC Multi-Circuito y resultados validados) junto con los enlaces
    al repositorio de GitHub y a la presentación interactiva.
    """
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            **1. Gemelo Digital PIML (LightGBM 100 % causal)**
            - Modela el tiempo por micro-sector de `50 m` usando física cinemática (`t_kin_prev`) + residuos aprendidos.
            - Entrenado en **7 circuitos secos** (`TRAIN_ROUNDS`) y validado *Zero-Shot* en circuitos jamás vistos.
            - Sin fuga de datos: no usa variables futuras ni etiquetas de clustering.

            **2. Control Continuo MGU-K (SAC Multi-Circuito)**
            - Espacio de acción continuo `Box([-1, 1])` con **frenada regenerativa proporcional (*trail braking*)**.
            - **15 observaciones agnósticas al trazado**: estado físico + *lookahead* (`+150 m`, `+400 m`, distancia a la próxima frenada) + contexto reglamentario FIA (`MJ/vuelta` y `kW`).
            - Entrenado **exclusivamente en los mismos 7 circuitos** (`100.000` pasos) → generaliza *Zero-Shot* a los otros **16 Grandes Premios**.
            """
        )
    with col_b:
        st.markdown(
            """
            **Resultados clave validados (vueltas oficiales FIA)**
            - **4 circuitos Zero-Shot oficiales** (`Mónaco`, `Silverstone`, `Bakú`, `Qatar`):
              **`0` pasos agotados** y **`-0.059 s/v`** en media frente a agentes especialistas entrenados circuito a circuito.
            - **Calendario completo (`23/23` GPs):** ganancia media de **`~3.5 s/v`** frente a política `Eco` y desvío medio absoluto del **`2.27 %`** vs. mediana real F1 2026.
            - **Robustez *What-if*:** responde de forma físicamente coherente al modificar límites FIA (`MJ/v`, `MGU-K kW`), potencia del `ICE` (`300–500 kW`), `SoC` inicial o frenada sin re-entrenar.

            **Enlaces del proyecto**
            - [Presentación interactiva en GitHub Pages](https://borjabg.github.io/F1-2026-power-unit-ml/)
            - [Código fuente y documentación en GitHub](https://github.com/BorjaBG/F1-2026-power-unit-ml)
            """
        )


piml_model, piml_name, sac_model, sac_name = get_models()

# 4. Barra lateral (Sidebar) con controles interactivos
with st.sidebar:
    st.header("Configuración de carrera")

    round_options = list(CIRCUITS_2026.keys())
    selected_round = st.selectbox(
        "Gran Premio (Calendario 2026)",
        options=round_options,
        index=round_options.index(15),  # Bakú por defecto
        format_func=lambda r: (
            f"R{r:02d} — {CIRCUITS_2026[r][0].replace(' Grand Prix', '')} "
            f"({'Train' if r in TRAIN_ROUNDS else 'Zero-Shot'})"
        ),
    )

    gp_name, gp_role, gp_cat, default_harvest_mj, default_power_kw, official_laps = CIRCUITS_2026[selected_round]
    st.info(
        f"**{gp_name}**\n\n"
        f"- Categoría: `{gp_cat}` | Split RL: `{'Train-7' if selected_round in TRAIN_ROUNDS else 'Zero-Shot'}`\n"
        f"- Normativa FIA: `{default_harvest_mj:.1f} MJ/vuelta` · `{int(default_power_kw)} kW`\n"
        f"- Distancia oficial: `{official_laps} vueltas` (`{100.0 / official_laps:.2f} kg/v`)"
    )

    n_laps = st.slider(
        "Número de vueltas",
        min_value=5,
        max_value=80,
        value=int(official_laps),
        step=1,
        key=f"laps_{selected_round}",
        help=f"Por defecto: distancia oficial FIA del {gp_name} ({official_laps} vueltas).",
    )
    soc_init = st.slider("Batería inicial — SoC (MJ)", min_value=0.5, max_value=4.0, value=SOC_INIT_MJ, step=0.1)
    proportional_braking = st.toggle("Frenada regenerativa proporcional (trail braking)", value=True)

    with st.expander("Escenario What-if reglamentario (FIA)"):
        st.caption("Modifica los límites FIA del circuito para ver cómo reacciona el agente sin re-entrenar.")
        custom_harvest_mj = st.slider(
            "Límite recarga por vuelta (MJ)",
            min_value=5.0,
            max_value=9.5,
            value=float(default_harvest_mj),
            step=0.5,
            key=f"harvest_{selected_round}",
        )
        custom_power_kw = st.slider(
            "Potencia máxima MGU-K (kW)",
            min_value=200.0,
            max_value=350.0,
            value=float(default_power_kw),
            step=25.0,
            key=f"power_{selected_round}",
        )
        custom_ice_kw = st.slider(
            "Potencia máxima ICE (kW)",
            min_value=300.0,
            max_value=500.0,
            value=400.0,
            step=10.0,
            key=f"ice_{selected_round}",
            help="Referencia FIA 2026: 400 kW (~536 CV). Permite simular desde modo ahorro (300 kW) hasta ICE de alta potencia (500 kW).",
        )

    st.divider()
    st.caption(f"PIML: `{piml_name}`\n\nRL: `{sac_name}`")
    if st.button("Sobre el proyecto", use_container_width=True):
        show_about_dialog()
    st.link_button(
        "Ver presentación (GitHub Pages)",
        "https://borjabg.github.io/F1-2026-power-unit-ml/",
        use_container_width=True,
    )

# 5. Cabecera global de la aplicación (independiente del circuito simulado)
st.markdown(
    """
    <div class="app-topbar">
      <div class="app-topbar-brand">
        <span class="f1-pill">F1 2026</span>
        <span class="app-topbar-title">POWER UNIT ML — SIMULADOR PIT-WALL</span>
      </div>
      <div class="app-topbar-tag">PIML + RL · 23 GPs</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 5b. Simulación en vivo (< 1 segundo)
pack = get_circuit_pack(selected_round)
env = MultiCircuit2026Env(
    packs_by_round={selected_round: pack},
    rounds=[selected_round],
    n_laps=n_laps,
    fixed_round=selected_round,
    proportional_braking=proportional_braking,
    override_soc_init_mj=soc_init,
    override_max_harvest_mj=custom_harvest_mj,
    override_max_power_kw=custom_power_kw,
    ice_power_kw=custom_ice_kw,
)

res_sac = eval_policy(env, model=sac_model)
res_eco = eval_policy(env, fixed_action=-1.0)
res_atk = eval_policy(env, fixed_action=1.0)

# 5c. Cabecera del circuito simulado con barra ERS animada conectada al SoC real
soc_pct = int(np.clip((res_sac["soc_last_mj"] / SOC_MAX_MJ) * 100.0, 4.0, 100.0))
ers_color = (
    COLORS["ers_green"]
    if res_sac["soc_last_mj"] >= SOC_TARGET_MJ
    else (COLORS["warn_amber"] if res_sac["soc_last_mj"] >= 1.0 else COLORS["f1_red"])
)
split_label = "Train-7" if selected_round in TRAIN_ROUNDS else "Zero-Shot"
st.markdown(
    f"""
    <div class="hud-header">
      <div>
        <div class="hud-brand">
          <span class="gp-pill">R{selected_round:02d}</span>
          <span class="hud-title">{gp_name}</span>
        </div>
        <div class="hud-sub">
          {n_laps} vueltas · Categoría {gp_cat} · Split {split_label} · FIA {custom_harvest_mj:.1f} MJ/v · {int(custom_ice_kw)} kW ICE · {int(custom_power_kw)} kW MGU-K
        </div>
      </div>
      <div class="hud-badge" style="color:{ers_color};">
        <span>ERS {res_sac['soc_last_mj']:.2f} / {SOC_MAX_MJ:.1f} MJ</span>
        <div class="ers-track">
          <div class="ers-fill" style="width:{soc_pct}%; background:linear-gradient(90deg, {ers_color}, #38bdf8);"></div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# 6. Tarjetas de KPIs principales (4 columnas)
delta_vs_eco = res_sac["mean_lap_s"] - res_eco["mean_lap_s"]
col1, col2, col3, col4 = st.columns(4)
col1.metric("Tiempo medio (SAC)", f"{res_sac['mean_lap_s']:.3f} s/v", f"{delta_vs_eco:+.3f} s vs Eco", delta_color="inverse")
col2.metric("Pasos batería agotada", f"{res_sac['depleted_steps']}", f"Ataque: {res_atk['depleted_steps']}", delta_color="off")
col3.metric(f"SoC final (V{n_laps})", f"{res_sac['soc_last_mj']:.2f} MJ", "Objetivo: 2.00 MJ", delta_color="off")
col4.metric("Suavidad MGU-K (|Δp|)", f"{res_sac['smoothness_kw']:.1f} kW", f"Sesión base: {pack['session_used']}", delta_color="off")

# 7. Funciones de visualización interactiva con Plotly
def plot_full_lap_plotly(res_sac: dict, res_eco: dict, gp_name: str, max_power_kw: float) -> go.Figure:
    """Construye una figura Plotly de 3 paneles sincronizados para la última vuelta.

    Args:
        res_sac (dict): Resultados de :func:`eval_policy` para el agente SAC.
        res_eco (dict): Resultados de :func:`eval_policy` para la política Eco.
        gp_name (str): Nombre oficial del Gran Premio.
        max_power_kw (float): Límite de potencia MGU-K aplicado en la simulación (kW).

    Returns:
        go.Figure: Figura interactiva con Velocidad, Potencia MGU-K y SoC sincronizados.
    """
    dist = res_sac["last_lap_dist_m"]
    p_kw = res_sac["last_lap_p_kw"]
    p_deploy = np.where(p_kw >= 0, p_kw, 0.0)
    p_harvest = np.where(p_kw < 0, p_kw, 0.0)

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "Velocidad (km/h) — SAC Generalista vs. Eco",
            "Potencia MGU-K (kW) — Despliegue (+) vs. Regeneración (-)",
            "Estado de carga de batería — SoC (MJ)",
        ),
    )

    # Panel 1: Velocidad
    fig.add_trace(
        go.Scatter(
            x=dist,
            y=res_sac["last_lap_speed_kmh"],
            name="Velocidad SAC",
            line=dict(color=COLORS["tele_cyan"], width=2.4),
            hovertemplate="%{x:.0f} m | %{y:.1f} km/h<extra>SAC</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=dist,
            y=res_eco["last_lap_speed_kmh"],
            name="Velocidad Eco",
            line=dict(color=COLORS["text_muted"], width=1.4, dash="dot"),
            hovertemplate="%{x:.0f} m | %{y:.1f} km/h<extra>Eco</extra>",
        ),
        row=1,
        col=1,
    )

    # Panel 2: Potencia MGU-K (despliegue rojo F1, recarga verde ERS)
    fig.add_trace(
        go.Bar(
            x=dist,
            y=p_deploy,
            name="Despliegue (+kW)",
            marker_color=COLORS["f1_red"],
            opacity=0.90,
            hovertemplate="%{x:.0f} m | +%{y:.0f} kW<extra>Despliegue</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=dist,
            y=p_harvest,
            name="Regeneración (-kW)",
            marker_color=COLORS["ers_green"],
            opacity=0.88,
            hovertemplate="%{x:.0f} m | %{y:.0f} kW<extra>Recarga</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(y=max_power_kw, line_dash="dash", line_color=COLORS["text_muted"], opacity=0.5, row=2, col=1)
    fig.add_hline(y=0, line_color="rgba(255,255,255,0.25)", row=2, col=1)

    # Panel 3: SoC batería
    fig.add_trace(
        go.Scatter(
            x=dist,
            y=res_sac["last_lap_soc_mj"],
            name="SoC batería (MJ)",
            fill="tozeroy",
            line=dict(color=COLORS["warn_amber"], width=2.3),
            fillcolor="rgba(245, 158, 11, 0.18)",
            hovertemplate="%{x:.0f} m | %{y:.2f} MJ<extra>SoC</extra>",
        ),
        row=3,
        col=1,
    )
    fig.add_hline(y=SOC_TARGET_MJ, line_dash="dash", line_color=COLORS["ers_green"], opacity=0.65, row=3, col=1)

    fig.update_yaxes(title_text="km/h", gridcolor="rgba(255,255,255,0.06)", row=1, col=1)
    fig.update_yaxes(
        title_text="kW",
        range=[-380, max(380, max_power_kw + 30)],
        gridcolor="rgba(255,255,255,0.06)",
        row=2,
        col=1,
    )
    fig.update_yaxes(
        title_text="MJ",
        range=[0, SOC_MAX_MJ + 0.25],
        gridcolor="rgba(255,255,255,0.06)",
        row=3,
        col=1,
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
    fig.update_xaxes(title_text="Distancia en la vuelta (m)", row=3, col=1)

    fig.update_layout(
        title=dict(text=f"Telemetría de última vuelta — {gp_name}", font=dict(color=COLORS["text_main"])),
        paper_bgcolor=COLORS["bg_panel"],
        plot_bgcolor=COLORS["bg_dark"],
        font=dict(color=COLORS["text_main"], family="Segoe UI, system-ui, sans-serif"),
        height=720,
        barmode="overlay",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(l=55, r=25, t=85, b=45),
    )
    return fig


def plot_race_evolution_plotly(res_sac: dict, res_eco: dict, res_atk: dict, gp_name: str) -> go.Figure:
    """Construye una figura Plotly de 2 paneles para la evolución multi-vuelta.

    Args:
        res_sac (dict): Resultados del agente SAC generalista.
        res_eco (dict): Resultados de la política Eco (-1.0).
        res_atk (dict): Resultados de la política Ataque (+1.0).
        gp_name (str): Nombre oficial del Gran Premio.

    Returns:
        go.Figure: Figura interactiva con SoC por vuelta y tiempos por vuelta.
    """
    laps = np.arange(1, len(res_sac["soc_by_lap"]) + 1)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.09,
        subplot_titles=(
            "Estado de batería al cruzar meta — SoC (MJ)",
            "Ritmo de carrera — Tiempo por vuelta (s) con consumo de combustible",
        ),
    )

    # Panel 1: SoC por vuelta
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_sac["soc_by_lap"],
            name="SAC Generalista",
            line=dict(color=COLORS["tele_cyan"], width=2.6),
            hovertemplate="V%{x} | %{y:.2f} MJ<extra>SAC</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_eco["soc_by_lap"],
            name="Eco (-1.0)",
            line=dict(color=COLORS["ers_green"], width=1.6, dash="dash"),
            hovertemplate="V%{x} | %{y:.2f} MJ<extra>Eco</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_atk["soc_by_lap"],
            name="Ataque (+1.0)",
            line=dict(color=COLORS["f1_red"], width=1.6, dash="dot"),
            hovertemplate="V%{x} | %{y:.2f} MJ<extra>Ataque</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_hline(y=SOC_TARGET_MJ, line_dash="dash", line_color=COLORS["warn_amber"], opacity=0.65, row=1, col=1)

    # Panel 2: Tiempos por vuelta
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_sac["lap_times"],
            name="SAC (tiempo)",
            showlegend=False,
            line=dict(color=COLORS["tele_cyan"], width=2.6),
            hovertemplate="V%{x} | %{y:.3f} s<extra>SAC</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_eco["lap_times"],
            name="Eco (tiempo)",
            showlegend=False,
            line=dict(color=COLORS["ers_green"], width=1.6, dash="dash"),
            hovertemplate="V%{x} | %{y:.3f} s<extra>Eco</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_atk["lap_times"],
            name="Ataque (tiempo)",
            showlegend=False,
            line=dict(color=COLORS["f1_red"], width=1.6, dash="dot"),
            hovertemplate="V%{x} | %{y:.3f} s<extra>Ataque</extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="SoC (MJ)", range=[-0.1, SOC_MAX_MJ + 0.25], gridcolor="rgba(255,255,255,0.06)", row=1, col=1)
    fig.update_yaxes(title_text="Tiempo (s)", gridcolor="rgba(255,255,255,0.06)", row=2, col=1)
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
    fig.update_xaxes(title_text="Número de vuelta", row=2, col=1)

    fig.update_layout(
        title=dict(text=f"Evolución de carrera ({len(laps)} vueltas) — {gp_name}", font=dict(color=COLORS["text_main"])),
        paper_bgcolor=COLORS["bg_panel"],
        plot_bgcolor=COLORS["bg_dark"],
        font=dict(color=COLORS["text_main"], family="Segoe UI, system-ui, sans-serif"),
        height=640,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(l=55, r=25, t=85, b=45),
    )
    return fig


def plot_real_validation_plotly(
    res_sac: dict, res_eco: dict, pack: dict, gp_name: str
) -> tuple[go.Figure, go.Figure | None]:
    """Construye las gráficas de validación frente a telemetría real F1 2026.

    Args:
        res_sac (dict): Resultados simulados del agente SAC.
        res_eco (dict): Resultados simulados de la política Eco.
        pack (dict): Paquete del circuito con telemetría y tiempos reales.
        gp_name (str): Nombre oficial del Gran Premio.

    Returns:
        tuple[go.Figure, go.Figure | None]: Figura de comparación de velocidad vuelta
            completa y figura del histograma de tiempos reales (o ``None`` si faltan).
    """
    dist = res_sac["last_lap_dist_m"]
    v_sim = res_sac["last_lap_speed_kmh"]
    v_real = pack["speed_mean"]

    fig_speed = go.Figure()
    fig_speed.add_trace(
        go.Scatter(
            x=dist,
            y=v_real,
            name="F1 2026 Real (mediana)",
            line=dict(color=COLORS["warn_amber"], width=2.2, dash="dash"),
            hovertemplate="%{x:.0f} m | %{y:.1f} km/h<extra>Real F1</extra>",
        )
    )
    fig_speed.add_trace(
        go.Scatter(
            x=dist,
            y=v_sim,
            name="Simulador SAC",
            line=dict(color=COLORS["tele_cyan"], width=2.4),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.12)",
            hovertemplate="%{x:.0f} m | %{y:.1f} km/h<extra>SAC</extra>",
        )
    )
    fig_speed.update_layout(
        title=dict(text=f"Perfil de velocidad: Simulador SAC vs. F1 2026 Real — {gp_name}", font=dict(color=COLORS["text_main"])),
        xaxis=dict(title="Distancia en la vuelta (m)", gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title="Velocidad (km/h)", gridcolor="rgba(255,255,255,0.06)"),
        paper_bgcolor=COLORS["bg_panel"],
        plot_bgcolor=COLORS["bg_dark"],
        font=dict(color=COLORS["text_main"], family="Segoe UI, system-ui, sans-serif"),
        height=390,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(l=55, r=25, t=70, b=45),
    )

    real_laps = pack.get("real_lap_times", np.array([]))
    fig_hist = None
    if len(real_laps) >= 5:
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Histogram(
                x=real_laps,
                nbinsx=28,
                name="Vueltas reales F1 2026",
                marker_color="rgba(148, 163, 184, 0.45)",
                marker_line_color="rgba(241, 245, 249, 0.25)",
                marker_line_width=1,
            )
        )
        fig_hist.add_vline(
            x=pack["real_median_lap_s"],
            line_dash="dash",
            line_color=COLORS["warn_amber"],
            line_width=2.2,
            annotation_text=f"Mediana real ({pack['real_median_lap_s']:.2f} s)",
            annotation_position="top right",
            annotation_font_color=COLORS["warn_amber"],
        )
        fig_hist.add_vline(
            x=res_sac["mean_lap_s"],
            line_color=COLORS["tele_cyan"],
            line_width=2.8,
            annotation_text=f"SAC ({res_sac['mean_lap_s']:.2f} s)",
            annotation_position="top left",
            annotation_font_color=COLORS["tele_cyan"],
        )
        fig_hist.add_vline(
            x=res_eco["mean_lap_s"],
            line_dash="dot",
            line_color=COLORS["ers_green"],
            line_width=2.0,
            annotation_text=f"Eco ({res_eco['mean_lap_s']:.2f} s)",
            annotation_position="bottom right",
            annotation_font_color=COLORS["ers_green"],
        )
        fig_hist.update_layout(
            title=dict(
                text=f"Distribución de tiempos de vuelta reales ({len(real_laps)} vueltas limpias) — {gp_name}",
                font=dict(color=COLORS["text_main"]),
            ),
            xaxis=dict(title="Tiempo de vuelta (s)", gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(title="Frecuencia", gridcolor="rgba(255,255,255,0.06)"),
            paper_bgcolor=COLORS["bg_panel"],
            plot_bgcolor=COLORS["bg_dark"],
            font=dict(color=COLORS["text_main"], family="Segoe UI, system-ui, sans-serif"),
            height=340,
            showlegend=False,
            margin=dict(l=55, r=25, t=70, b=45),
        )

    return fig_speed, fig_hist


# 8. Pestañas de análisis (100 % enfocadas a la simulación actual)
tab_lap, tab_pu, tab_race, tab_real, tab_table = st.tabs(
    [
        "Telemetría de vuelta completa",
        "Animación Power Unit (en vivo)",
        "Evolución de carrera",
        "Validación vs. F1 Real",
        "Tabla comparativa",
    ]
)

with tab_lap:
    st.caption(
        "Haz clic y arrastra sobre cualquier tramo para hacer zoom sincronizado en los 3 paneles "
        "(doble clic para restablecer)."
    )
    fig_lap = plot_full_lap_plotly(res_sac, res_eco, gp_name, custom_power_kw)
    st.plotly_chart(fig_lap, use_container_width=True)

with tab_pu:
    st.caption(
        "Reproducción animada de la Unidad de Potencia 2026 conectada a la última vuelta simulada "
        f"de {gp_name}: observa los cambios entre Despliegue, Super-Clipping, Solo ICE y Frenada Regenerativa."
    )
    cmap = get_circuit_maps().get(str(selected_round), {})
    pu_html = build_pu_animation_html(
        dist_m=res_sac["last_lap_dist_m"].tolist(),
        speed_kmh=res_sac["last_lap_speed_kmh"].tolist(),
        p_kw=res_sac["last_lap_p_kw"].tolist(),
        soc_mj=res_sac["last_lap_soc_mj"].tolist(),
        is_braking=(pack["brake_pct"] > 0.25).tolist(),
        gp_name=gp_name,
        soc_max_mj=SOC_MAX_MJ,
        ice_power_kw=custom_ice_kw,
        track_x=cmap.get("x"),
        track_y=cmap.get("y"),
    )
    components.html(pu_html, height=1120, scrolling=False)

with tab_race:
    st.caption(
        "Compara cómo gestiona la batería el agente SAC frente a Eco y Ataque a lo largo de la carrera "
        "(observa el colapso de Ataque al agotar el SoC y la mejora progresiva al quemar combustible)."
    )
    fig_race = plot_race_evolution_plotly(res_sac, res_eco, res_atk, gp_name)
    st.plotly_chart(fig_race, use_container_width=True)

with tab_real:
    st.caption(
        "Validación física directa comparando la vuelta simulada por el agente SAC frente a los datos "
        f"reales de telemetría y tiempos de carrera F1 2026 de {gp_name}."
    )
    v_sim = res_sac["last_lap_speed_kmh"]
    v_real = pack["speed_mean"]
    corr_v = float(np.corrcoef(v_sim, v_real)[0, 1]) if len(v_sim) > 2 else float("nan")
    mae_v = float(np.mean(np.abs(v_sim - v_real)))
    real_med = pack.get("real_median_lap_s", float("nan"))
    real_p10 = pack.get("real_p10_lap_s", float("nan"))

    r1, r2, r3, r4 = st.columns(4)
    if not np.isnan(real_med):
        err_med_pct = ((res_sac["mean_lap_s"] - real_med) / real_med) * 100.0
        r1.metric("Mediana real F1 2026", f"{real_med:.2f} s/v", f"SAC: {err_med_pct:+.2f} %", delta_color="off")
    else:
        r1.metric("Mediana real F1 2026", "N/D")

    if not np.isnan(real_p10):
        err_p10_pct = ((res_sac["mean_lap_s"] - real_p10) / real_p10) * 100.0
        r2.metric("Ritmo real p10 (cabeza)", f"{real_p10:.2f} s/v", f"SAC: {err_p10_pct:+.2f} %", delta_color="off")
    else:
        r2.metric("Ritmo real p10 (cabeza)", "N/D")

    r3.metric("Correlación velocidad (r)", f"{corr_v:.4f}", "Perfil vuelta completa", delta_color="off")
    r4.metric("MAE velocidad", f"{mae_v:.1f} km/h", f"Sesión: {pack['session_used']}", delta_color="off")

    fig_speed_real, fig_hist_real = plot_real_validation_plotly(res_sac, res_eco, pack, gp_name)
    st.plotly_chart(fig_speed_real, use_container_width=True)
    if fig_hist_real is not None:
        st.plotly_chart(fig_hist_real, use_container_width=True)
    else:
        st.info("No hay suficientes vueltas limpias en el archivo para dibujar el histograma de tiempos reales.")

    with st.expander("Metodología y criterios de validación física", expanded=True):
        st.markdown(
            """
            Esta pestaña contrasta la simulación del agente **SAC Generalista** frente a los registros reales de la
            temporada **F1 2026** contenidos en el dataset. Para interpretar correctamente cada métrica conviene
            tener en cuenta cuatro aspectos del modelado:

            1. **Validación principal sin anclaje (tiempos de vuelta e histograma):**
               El tiempo medio simulado (`s/v`) se obtiene integrando paso a paso el tiempo base del **Gemelo Digital
               PIML** (LightGBM 100 % causal), la variación cinemática generada por el **MGU-K** (`delta_a`) y el efecto
               del consumo de combustible (`100 kg → 0 kg`). El simulador **nunca recibe el `LapTime_s` real como entrada**.
               El histograma muestra únicamente vueltas limpias de carrera (filtrando pit-stops y Safety Car) y compara el
               ritmo del agente tanto con la **mediana real** (ritmo medio de parrilla con tráfico) como con el **percentil
               `p10`** (ritmo de cabeza con pista limpia).

            2. **Resolución de micro-sectores (`50 m`) y suavizado de la referencia real:**
               La curva *"F1 2026 Real (mediana)"* se construye agregando la telemetría de toda la parrilla en bloques
               espaciales de `50 m` (~90–120 puntos por vuelta). Por eso resulta más suave que una vuelta individual bruta
               de un solo piloto (donde hay picos muy estrechos en el vértice de cada curva, rebufos y variaciones de agarre).

            3. **Estabilidad numérica en carrera completa (anclaje `70/30` de velocidad):**
               Sin un modelo propietario de neumáticos, carga aerodinámica y agarre lateral por equipo, dejar la velocidad
               completamente libre (*open-loop*) durante ~5.000 pasos consecutivos provocaría deriva acumulada. Por ello,
               en cada micro-sector la velocidad de estado se actualiza como `0.7 × velocidad_mediana_trazado + 0.3 ×
               velocidad_física_PIML_MGUK`. En consecuencia, la **correlación `r` y el `MAE` de velocidad** verifican que
               el bucle cerrado es coherente y no diverge, mientras que el **tiempo de vuelta frente a la distribución real**
               constituye la prueba física más exigente.

            4. **Control automático de calidad de telemetría (`R → Q`):**
               Por defecto se emplea la sesión de carrera (`R`). Si una ronda presenta telemetría de carrera incompleta o
               degradada (`< 500` filas, deceleración nula o `> 50 %` de sectores en frenada, como ocurre en R11 Hungría),
               el entorno cambia automáticamente a la sesión de clasificación (`Q`), indicándolo en la tarjeta `Sesión`.
            """
        )

with tab_table:
    st.subheader(f"Comparativa de estrategias — {gp_name} ({n_laps} vueltas)")
    df_summary = pd.DataFrame(
        [
            {
                "Estrategia": "SAC Generalista (RL continuo)",
                "Tiempo medio (s/v)": round(res_sac["mean_lap_s"], 3),
                "Tiempo total (s)": round(res_sac["total_time_s"], 2),
                "Delta vs Eco (s/v)": round(res_sac["mean_lap_s"] - res_eco["mean_lap_s"], 3),
                "Pasos agotados": res_sac["depleted_steps"],
                "SoC medio (MJ)": round(res_sac["soc_mean_mj"], 2),
                f"SoC V{n_laps} (MJ)": round(res_sac["soc_last_mj"], 2),
                "Suavidad |Δp| (kW)": round(res_sac["smoothness_kw"], 1),
            },
            {
                "Estrategia": "Eco constante (a = -1.0)",
                "Tiempo medio (s/v)": round(res_eco["mean_lap_s"], 3),
                "Tiempo total (s)": round(res_eco["total_time_s"], 2),
                "Delta vs Eco (s/v)": 0.0,
                "Pasos agotados": res_eco["depleted_steps"],
                "SoC medio (MJ)": round(res_eco["soc_mean_mj"], 2),
                f"SoC V{n_laps} (MJ)": round(res_eco["soc_last_mj"], 2),
                "Suavidad |Δp| (kW)": round(res_eco["smoothness_kw"], 1),
            },
            {
                "Estrategia": "Ataque constante (a = +1.0)",
                "Tiempo medio (s/v)": round(res_atk["mean_lap_s"], 3),
                "Tiempo total (s)": round(res_atk["total_time_s"], 2),
                "Delta vs Eco (s/v)": round(res_atk["mean_lap_s"] - res_eco["mean_lap_s"], 3),
                "Pasos agotados": res_atk["depleted_steps"],
                "SoC medio (MJ)": round(res_atk["soc_mean_mj"], 2),
                f"SoC V{n_laps} (MJ)": round(res_atk["soc_last_mj"], 2),
                "Suavidad |Δp| (kW)": round(res_atk["smoothness_kw"], 1),
            },
        ]
    )
    st.dataframe(df_summary, use_container_width=True, hide_index=True)
