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
from src.utils.i18n import get_texts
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

# Tipografía Pit-Wall / HUD técnico (Chakra Petch + Inter + Oxanium)
FONT_IMPORT_URL = (
    "https://fonts.googleapis.com/css2?"
    "family=Chakra+Petch:ital,wght@0,600;0,700;1,700&"
    "family=Inter:wght@400;500;600;700&"
    "family=Oxanium:wght@500;600;700;800&display=swap"
)
FONT_DISPLAY = '"Chakra Petch", "Segoe UI", system-ui, sans-serif'
FONT_BODY = '"Inter", "Segoe UI", system-ui, sans-serif'
FONT_MONO = '"Oxanium", "Consolas", monospace'

st.markdown(
    f"""
    <style>
      @import url('{FONT_IMPORT_URL}');

      html, body, .stApp, .stMarkdown, p, label, li, button, input, select, textarea,
      h1, h2, h3, h4, h5, h6, div[data-baseweb="select"], div[data-testid="stSidebar"] {{
        font-family: {FONT_BODY};
      }}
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
        font-family: {FONT_DISPLAY};
        font-size: 1.95rem;
        font-weight: 900;
        color: #ffffff;
        letter-spacing: 0.05em;
        line-height: 1.1;
      }}
      .app-topbar-tag {{
        font-family: {FONT_MONO};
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
        font-family: {FONT_DISPLAY};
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
        font-family: {FONT_MONO};
        font-weight: 800;
        font-size: 0.90rem;
      }}
      .hud-title {{
        font-family: {FONT_DISPLAY};
        font-size: 1.60rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: 0.02em;
        line-height: 1.15;
      }}
      .hud-sub {{
        font-family: {FONT_BODY};
        font-size: 0.88rem;
        color: {COLORS['text_muted']};
        margin-top: 4px;
      }}
      .hud-badge {{
        display: flex;
        align-items: center;
        gap: 10px;
        font-family: {FONT_MONO};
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
      .kpi-grid {{
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 14px;
        margin-bottom: 18px;
      }}
      .kpi-card {{
        position: relative;
        background: {COLORS['bg_card']};
        border: 1px solid {COLORS['border']};
        border-top: 2px solid rgba(56, 189, 248, 0.50);
        border-radius: 10px;
        padding: 13px 16px 12px 16px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 102px;
      }}
      .kpi-card.accent-green {{ border-top-color: rgba(0, 230, 118, 0.65); }}
      .kpi-card.accent-amber {{ border-top-color: rgba(245, 158, 11, 0.75); }}
      .kpi-card.accent-red {{ border-top-color: rgba(225, 6, 0, 0.80); }}
      .kpi-head {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
      }}
      .kpi-label {{
        font-family: {FONT_BODY};
        font-size: 0.80rem;
        font-weight: 600;
        color: {COLORS['text_muted']};
        letter-spacing: 0.01em;
      }}
      .kpi-tip {{
        position: relative;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 17px;
        height: 17px;
        border-radius: 50%;
        border: 1px solid rgba(148, 163, 184, 0.35);
        color: {COLORS['text_muted']};
        font-family: {FONT_BODY};
        font-size: 0.68rem;
        font-weight: 700;
        cursor: help;
        flex-shrink: 0;
      }}
      .kpi-tip:hover {{
        color: #ffffff;
        border-color: {COLORS['tele_cyan']};
      }}
      .kpi-tip::after {{
        content: attr(data-tooltip);
        position: absolute;
        bottom: calc(100% + 9px);
        right: 0;
        width: 240px;
        padding: 9px 11px;
        border-radius: 8px;
        background: #0b0f17;
        border: 1px solid rgba(56, 189, 248, 0.45);
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.55);
        color: #e2e8f0;
        font-family: {FONT_BODY};
        font-size: 0.75rem;
        font-weight: 400;
        line-height: 1.4;
        white-space: normal;
        opacity: 0;
        pointer-events: none;
        transform: translateY(4px);
        transition: opacity 0.16s ease, transform 0.16s ease;
        z-index: 999;
      }}
      .kpi-tip:hover::after {{
        opacity: 1;
        transform: translateY(0);
      }}
      .kpi-value {{
        font-family: {FONT_MONO};
        font-variant-numeric: tabular-nums;
        font-size: 1.62rem;
        font-weight: 700;
        color: {COLORS['text_main']};
        line-height: 1.2;
        margin: 6px 0 4px 0;
      }}
      .kpi-sub {{
        font-family: {FONT_BODY};
        font-size: 0.78rem;
        font-weight: 500;
        color: {COLORS['text_muted']};
      }}
      .kpi-sub.good {{ color: {COLORS['ers_green']}; }}
      .kpi-sub.warn {{ color: {COLORS['warn_amber']}; }}
      .kpi-sub.bad {{ color: #ff6b63; }}
      button[data-baseweb="tab"] {{
        font-weight: 600;
      }}
      .sb-card {{
        background: {COLORS['bg_card']};
        border: 1px solid {COLORS['border']};
        border-left: 3px solid {COLORS['tele_cyan']};
        border-radius: 8px;
        padding: 10px 12px;
        margin: 4px 0 14px 0;
      }}
      .sb-card-title {{
        font-family: {FONT_DISPLAY};
        font-size: 0.92rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 8px;
      }}
      .sb-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 8px 10px;
      }}
      .sb-lbl {{
        font-family: {FONT_BODY};
        font-size: 0.68rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {COLORS['text_muted']};
      }}
      .sb-val {{
        font-family: {FONT_MONO};
        font-size: 0.86rem;
        font-weight: 700;
        color: {COLORS['text_main']};
      }}
      @media (max-width: 980px) {{
        .kpi-grid {{
          grid-template-columns: repeat(2, minmax(0, 1fr));
        }}
      }}
      @media (max-width: 640px) {{
        .block-container {{
          padding-top: 1.8rem !important;
          padding-left: 0.85rem !important;
          padding-right: 0.85rem !important;
        }}
        .app-topbar {{
          padding: 12px 14px;
          margin-bottom: 16px;
        }}
        .app-topbar-title {{
          font-size: 1.28rem;
        }}
        .f1-pill {{
          font-size: 0.88rem;
          padding: 4px 9px;
        }}
        .hud-header {{
          padding: 12px 14px;
        }}
        .hud-title {{
          font-size: 1.24rem;
        }}
        .hud-sub {{
          font-size: 0.78rem;
        }}
        .hud-badge {{
          width: 100%;
          justify-content: space-between;
        }}
        .kpi-grid {{
          gap: 10px;
        }}
        .kpi-card {{
          padding: 10px 12px;
          min-height: 90px;
        }}
        .kpi-value {{
          font-size: 1.28rem;
        }}
        .kpi-sub {{
          font-size: 0.72rem;
        }}
        .kpi-tip::after {{
          width: 180px;
          font-size: 0.72rem;
        }}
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
@st.dialog("F1 2026 Power Unit ML", width="large")
def show_about_dialog(t: dict[str, str]):
    """Muestra la arquitectura y métricas validadas del proyecto en una ventana modal.

    Renderiza el resumen técnico en dos columnas (Gemelo Digital PIML, Control
    Continuo SAC Multi-Circuito y resultados validados) en el idioma activo.

    Args:
        t (dict[str, str]): Diccionario de textos localizados devuelto por
            :func:`src.utils.i18n.get_texts`.
    """
    st.markdown(f"### {t['about_title']}")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(t["about_col_a"])
    with col_b:
        st.markdown(t["about_col_b"])


_, _, sac_model, _ = get_models()

# 4. Barra lateral (Sidebar) con selector de idioma y controles interactivos
with st.sidebar:
    url_lang = str(st.query_params.get("lang", "es")).lower()
    default_lang = "EN" if url_lang.startswith("en") else "ES"
    lang_choice = st.radio(
        "Idioma / Language",
        options=["ES", "EN"],
        index=0 if default_lang == "ES" else 1,
        horizontal=True,
        format_func=lambda code: "Español" if code == "ES" else "English",
    )
    lang = lang_choice.lower()
    if st.query_params.get("lang") != lang:
        st.query_params["lang"] = lang
    t = get_texts(lang)

    st.header(t["sb_header"])

    round_options = list(CIRCUITS_2026.keys())
    selected_round = st.selectbox(
        t["sb_gp_label"],
        options=round_options,
        index=round_options.index(15),  # Bakú por defecto
        format_func=lambda r: (
            f"R{r:02d} — {CIRCUITS_2026[r][0].replace(' Grand Prix', '')} "
            f"({'Train' if r in TRAIN_ROUNDS else 'Zero-Shot'})"
        ),
    )

    gp_name, _, gp_cat, default_harvest_mj, default_power_kw, official_laps = CIRCUITS_2026[selected_round]
    gp_cat_loc = t.get(f"cat_{gp_cat}", gp_cat)
    sb_split = "Train-7" if selected_round in TRAIN_ROUNDS else "Zero-Shot"
    st.markdown(
        f"""
        <div class="sb-card">
          <div class="sb-card-title">{gp_name}</div>
          <div class="sb-grid">
            <div><div class="sb-lbl">{t['sb_cat']}</div><div class="sb-val">{gp_cat_loc}</div></div>
            <div><div class="sb-lbl">{t['sb_split']}</div><div class="sb-val">{sb_split}</div></div>
            <div><div class="sb-lbl">{t['sb_harvest']}</div><div class="sb-val">{default_harvest_mj:.1f} MJ/{t['unit_lap']}</div></div>
            <div><div class="sb-lbl">{t['sb_fuel']}</div><div class="sb-val">{100.0 / official_laps:.2f} kg/{t['unit_lap']}</div></div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    n_laps = st.slider(
        t["sb_laps_label"],
        min_value=5,
        max_value=80,
        value=int(official_laps),
        step=1,
        key=f"laps_{selected_round}",
        help=t["sb_laps_help"].format(gp_name=gp_name, official_laps=official_laps),
    )
    soc_init = st.slider(t["sb_soc_label"], min_value=0.5, max_value=4.0, value=SOC_INIT_MJ, step=0.1)
    proportional_braking = st.toggle(t["sb_trail_label"], value=True)

    with st.expander(t["sb_whatif_title"]):
        st.caption(t["sb_whatif_caption"])
        custom_harvest_mj = st.slider(
            t["sb_harvest_slider"],
            min_value=5.0,
            max_value=9.5,
            value=float(default_harvest_mj),
            step=0.5,
            key=f"harvest_{selected_round}",
        )
        custom_power_kw = float(
            st.slider(
                t["sb_mguk_slider"],
                min_value=200,
                max_value=350,
                value=int(default_power_kw),
                step=25,
                key=f"power_{selected_round}",
            )
        )
        custom_ice_kw = float(
            st.slider(
                t["sb_ice_slider"],
                min_value=300,
                max_value=500,
                value=400,
                step=10,
                key=f"ice_{selected_round}",
                help=t["sb_ice_help"],
            )
        )

    st.divider()
    if st.button(t["sb_about_btn"], use_container_width=True):
        show_about_dialog(t)
    st.link_button(
        t["sb_pres_btn"],
        "https://borjabg.github.io/F1-2026-power-unit-ml/",
        use_container_width=True,
    )

# 5. Cabecera global de la aplicación (independiente del circuito simulado)
st.markdown(
    f"""
    <div class="app-topbar">
      <div class="app-topbar-brand">
        <span class="f1-pill">F1 2026</span>
        <span class="app-topbar-title">{t['topbar_title']}</span>
      </div>
      <div class="app-topbar-tag">{t['topbar_tag']}</div>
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

def format_lap_time(seconds: float) -> str:
    """Formatea un tiempo de vuelta en segundos al estándar F1 ``m:ss.sss``.

    Args:
        seconds (float): Tiempo de vuelta en segundos.

    Returns:
        str: Cadena formateada en ``m:ss.sss`` (o ``ss.sss s`` si es menor de 60 s).
    """
    if seconds < 60.0:
        return f"{seconds:.3f} s"
    mins = int(seconds // 60)
    rem = seconds - mins * 60.0
    return f"{mins}:{rem:06.3f}"


def format_race_delta(delta_s: float) -> str:
    """Formatea una diferencia acumulada de tiempo de carrera con signo explícito.

    Args:
        delta_s (float): Diferencia de tiempo en segundos (negativo indica ganancia).

    Returns:
        str: Cadena legible en minutos y segundos (ej. ``-5m 33.2s`` o ``-42.5 s``).
    """
    sign = "-" if delta_s < 0 else "+"
    abs_s = abs(delta_s)
    if abs_s < 60.0:
        return f"{sign}{abs_s:.1f} s"
    mins = int(abs_s // 60)
    rem = abs_s - mins * 60.0
    return f"{sign}{mins}m {rem:04.1f}s"


def render_kpi_grid(cards: list[dict[str, str]]) -> None:
    """Renderiza una fila de 4 tarjetas KPI estilizadas con tooltips explicativos.

    Args:
        cards (list[dict[str, str]]): Lista de diccionarios con las claves
            ``label``, ``value``, ``sub``, ``tooltip`` y las opcionales
            ``card_cls`` y ``sub_cls``.
    """
    items = []
    for c in cards:
        card_cls = f" {c['card_cls']}" if c.get("card_cls") else ""
        sub_cls = f" {c['sub_cls']}" if c.get("sub_cls") else ""
        items.append(
            f"""
            <div class="kpi-card{card_cls}">
              <div class="kpi-head">
                <span class="kpi-label">{c['label']}</span>
                <span class="kpi-tip" data-tooltip="{c['tooltip']}">?</span>
              </div>
              <div class="kpi-value">{c['value']}</div>
              <div class="kpi-sub{sub_cls}">{c['sub']}</div>
            </div>
            """
        )
    st.markdown(f'<div class="kpi-grid">{"".join(items)}</div>', unsafe_allow_html=True)


# 5c. Cabecera del circuito simulado con barra ERS animada conectada al SoC real
soc_pct = int(np.clip((res_sac["soc_last_mj"] / SOC_MAX_MJ) * 100.0, 4.0, 100.0))
ers_color = (
    COLORS["ers_green"]
    if res_sac["soc_last_mj"] >= SOC_TARGET_MJ
    else (COLORS["warn_amber"] if res_sac["soc_last_mj"] >= 1.0 else COLORS["f1_red"])
)
split_label = "Train-7" if selected_round in TRAIN_ROUNDS else "Zero-Shot"
session_label = t["session_R"] if pack["session_used"] == "R" else t["session_Q"]
st.markdown(
    f"""
    <div class="hud-header">
      <div>
        <div class="hud-brand">
          <span class="gp-pill">R{selected_round:02d}</span>
          <span class="hud-title">{gp_name}</span>
        </div>
        <div class="hud-sub">
          {n_laps} {t['hud_laps']} · {t['hud_cat']} {gp_cat_loc} · {t['hud_split']} {split_label} · {t['hud_base']} {session_label} · FIA {custom_harvest_mj:.1f} MJ/{t['unit_lap']} · {int(custom_ice_kw)} kW ICE · {int(custom_power_kw)} kW MGU-K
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

# 6. Tarjetas de KPIs principales (4 columnas personalizadas con tooltips)
delta_vs_eco = res_sac["mean_lap_s"] - res_eco["mean_lap_s"]
delta_race_s = delta_vs_eco * n_laps
total_steps = max(1, len(res_sac["last_lap_dist_m"]) * n_laps)
dep_sac_pct = (res_sac["depleted_steps"] / total_steps) * 100.0
dep_atk_pct = (res_atk["depleted_steps"] / total_steps) * 100.0

lap_str = format_lap_time(res_sac["mean_lap_s"])
eco_delta_cls = "good" if delta_vs_eco < 0 else ("bad" if delta_vs_eco > 0 else "")
race_delta_str = format_race_delta(delta_race_s)

dep_val_str = "0 %" if res_sac["depleted_steps"] == 0 else f"{dep_sac_pct:.1f} %"
dep_card_cls = "accent-green" if res_sac["depleted_steps"] == 0 else ("accent-amber" if dep_sac_pct < 2.0 else "accent-red")
dep_sub_str = t["kpi_dep_sub"].format(pct=dep_atk_pct)

real_med_kpi = pack.get("real_median_lap_s", float("nan"))
if np.isfinite(real_med_kpi) and real_med_kpi > 0:
    err_real_pct = ((res_sac["mean_lap_s"] - real_med_kpi) / real_med_kpi) * 100.0
    real_val_str = f"{err_real_pct:+.2f} %"
    real_sub_str = t["kpi_real_sub"].format(med=format_lap_time(real_med_kpi))
    real_card_cls = "accent-green" if abs(err_real_pct) <= 3.0 else ("accent-amber" if abs(err_real_pct) <= 6.0 else "")
else:
    real_val_str = t["nd"]
    real_sub_str = t["kpi_real_na"]
    real_card_cls = ""

render_kpi_grid(
    [
        {
            "label": t["kpi_pace_lbl"],
            "value": lap_str,
            "sub": t["kpi_pace_sub"].format(delta=delta_vs_eco),
            "tooltip": t["kpi_pace_tip"],
            "sub_cls": eco_delta_cls,
        },
        {
            "label": t["kpi_gain_lbl"],
            "value": race_delta_str,
            "sub": t["kpi_gain_sub"].format(n_laps=n_laps),
            "tooltip": t["kpi_gain_tip"],
        },
        {
            "label": t["kpi_dep_lbl"],
            "value": dep_val_str,
            "sub": dep_sub_str,
            "tooltip": t["kpi_dep_tip"],
            "card_cls": dep_card_cls,
        },
        {
            "label": t["kpi_real_lbl"],
            "value": real_val_str,
            "sub": real_sub_str,
            "tooltip": t["kpi_real_tip"],
            "card_cls": real_card_cls,
        },
    ]
)

# 7. Funciones de visualización interactiva con Plotly
def plot_full_lap_plotly(
    res_sac: dict, res_eco: dict, gp_name: str, max_power_kw: float, t: dict[str, str]
) -> go.Figure:
    """Construye una figura Plotly de 3 paneles sincronizados para la última vuelta.

    Args:
        res_sac (dict): Resultados de :func:`eval_policy` para el agente SAC.
        res_eco (dict): Resultados de :func:`eval_policy` para la política Eco.
        gp_name (str): Nombre oficial del Gran Premio.
        max_power_kw (float): Límite de potencia MGU-K aplicado en la simulación (kW).
        t (dict[str, str]): Diccionario de textos localizados.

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
        vertical_spacing=0.11,
        subplot_titles=(t["g1_sub1"], t["g1_sub2"], t["g1_sub3"]),
    )

    # Panel 1: Velocidad
    fig.add_trace(
        go.Scatter(
            x=dist,
            y=res_sac["last_lap_speed_kmh"],
            name=t["g1_tr_sac"],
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
            name=t["g1_tr_eco"],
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
            name=t["g1_tr_dep"],
            marker_color=COLORS["f1_red"],
            opacity=0.90,
            hovertemplate=f"%{{x:.0f}} m | +%{{y:.0f}} kW<extra>{t['g1_hv_dep']}</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=dist,
            y=p_harvest,
            name=t["g1_tr_harv"],
            marker_color=COLORS["ers_green"],
            opacity=0.88,
            hovertemplate=f"%{{x:.0f}} m | %{{y:.0f}} kW<extra>{t['g1_hv_harv']}</extra>",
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
            name=t["g1_tr_soc"],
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
    fig.update_xaxes(title_text=t["g1_xaxis"], row=3, col=1)

    fig.update_annotations(yshift=12, font=dict(size=15, color=COLORS["text_main"], family=FONT_DISPLAY))
    fig.update_layout(
        title=dict(
            text=t["g1_title"].format(gp_name=gp_name),
            y=0.985,
            font=dict(color=COLORS["text_main"], size=20, family=FONT_DISPLAY),
        ),
        paper_bgcolor=COLORS["bg_panel"],
        plot_bgcolor=COLORS["bg_dark"],
        font=dict(color=COLORS["text_main"], family=FONT_BODY),
        height=920,
        barmode="overlay",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.065, xanchor="right", x=1.0),
        margin=dict(l=60, r=25, t=145, b=50),
    )
    return fig


def plot_race_evolution_plotly(
    res_sac: dict, res_eco: dict, res_atk: dict, gp_name: str, t: dict[str, str]
) -> go.Figure:
    """Construye una figura Plotly de 2 paneles para la evolución multi-vuelta.

    Args:
        res_sac (dict): Resultados del agente SAC generalista.
        res_eco (dict): Resultados de la política Eco (-1.0).
        res_atk (dict): Resultados de la política Ataque (+1.0).
        gp_name (str): Nombre oficial del Gran Premio.
        t (dict[str, str]): Diccionario de textos localizados.

    Returns:
        go.Figure: Figura interactiva con SoC por vuelta y tiempos por vuelta.
    """
    laps = np.arange(1, len(res_sac["soc_by_lap"]) + 1)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=(t["g2_sub1"], t["g2_sub2"]),
    )

    # Panel 1: SoC por vuelta
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_sac["soc_by_lap"],
            name=t["g2_tr_sac"],
            line=dict(color=COLORS["tele_cyan"], width=2.6),
            hovertemplate="L%{x} | %{y:.2f} MJ<extra>SAC</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_eco["soc_by_lap"],
            name=t["g2_tr_eco"],
            line=dict(color=COLORS["ers_green"], width=1.8, dash="dash"),
            hovertemplate="L%{x} | %{y:.2f} MJ<extra>Eco</extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_atk["soc_by_lap"],
            name=t["g2_tr_atk"],
            line=dict(color="#ff4d4d", width=2.1, dash="dashdot"),
            hovertemplate=f"L%{{x}} | %{{y:.2f}} MJ<extra>{t['g2_tr_atk']}</extra>",
        ),
        row=1,
        col=1,
    )

    # Panel 2: Tiempos por vuelta
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_sac["lap_times"],
            name="SAC",
            showlegend=False,
            line=dict(color=COLORS["tele_cyan"], width=2.6),
            hovertemplate="L%{x} | %{y:.3f} s<extra>SAC</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_eco["lap_times"],
            name="Eco",
            showlegend=False,
            line=dict(color=COLORS["ers_green"], width=1.8, dash="dash"),
            hovertemplate="L%{x} | %{y:.3f} s<extra>Eco</extra>",
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=laps,
            y=res_atk["lap_times"],
            name=t["g2_tr_atk"],
            showlegend=False,
            line=dict(color="#ff4d4d", width=2.1, dash="dashdot"),
            hovertemplate=f"L%{{x}} | %{{y:.3f}} s<extra>{t['g2_tr_atk']}</extra>",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="SoC (MJ)", range=[-0.1, SOC_MAX_MJ + 0.25], gridcolor="rgba(255,255,255,0.06)", row=1, col=1)
    fig.update_yaxes(title_text=t["g2_yaxis_time"], gridcolor="rgba(255,255,255,0.06)", row=2, col=1)
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
    fig.update_xaxes(title_text=t["g2_xaxis"], row=2, col=1)

    fig.update_annotations(yshift=12, font=dict(size=15, color=COLORS["text_main"], family=FONT_DISPLAY))
    fig.add_hline(
        y=SOC_TARGET_MJ,
        line_dash="dash",
        line_color=COLORS["warn_amber"],
        opacity=0.70,
        annotation_text=t["g2_soc_target"].format(target=SOC_TARGET_MJ),
        annotation_position="top right",
        annotation_font=dict(color=COLORS["warn_amber"], size=11, family=FONT_BODY),
        row=1,
        col=1,
    )
    fig.update_layout(
        title=dict(
            text=t["g2_title"].format(n_laps=len(laps), gp_name=gp_name),
            y=0.98,
            font=dict(color=COLORS["text_main"], size=20, family=FONT_DISPLAY),
        ),
        paper_bgcolor=COLORS["bg_panel"],
        plot_bgcolor=COLORS["bg_dark"],
        font=dict(color=COLORS["text_main"], family=FONT_BODY),
        height=770,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1.0),
        margin=dict(l=60, r=25, t=140, b=50),
    )
    return fig


def plot_real_validation_plotly(
    res_sac: dict, res_eco: dict, pack: dict, gp_name: str, t: dict[str, str]
) -> tuple[go.Figure, go.Figure | None]:
    """Construye las gráficas de validación frente a telemetría real F1 2026.

    Args:
        res_sac (dict): Resultados simulados del agente SAC.
        res_eco (dict): Resultados simulados de la política Eco.
        pack (dict): Paquete del circuito con telemetría y tiempos reales.
        gp_name (str): Nombre oficial del Gran Premio.
        t (dict[str, str]): Diccionario de textos localizados.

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
            name=t["g3_tr_real"],
            line=dict(color=COLORS["warn_amber"], width=2.2, dash="dash"),
            hovertemplate="%{x:.0f} m | %{y:.1f} km/h<extra>Real F1</extra>",
        )
    )
    fig_speed.add_trace(
        go.Scatter(
            x=dist,
            y=v_sim,
            name=t["g3_tr_sim"],
            line=dict(color=COLORS["tele_cyan"], width=2.4),
            fill="tonexty",
            fillcolor="rgba(56, 189, 248, 0.12)",
            hovertemplate="%{x:.0f} m | %{y:.1f} km/h<extra>SAC</extra>",
        )
    )
    fig_speed.update_layout(
        title=dict(
            text=t["g3_title"].format(gp_name=gp_name),
            y=0.96,
            font=dict(color=COLORS["text_main"], size=19, family=FONT_DISPLAY),
        ),
        xaxis=dict(title=t["g3_xaxis"], gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(title=t["g3_yaxis"], gridcolor="rgba(255,255,255,0.06)"),
        paper_bgcolor=COLORS["bg_panel"],
        plot_bgcolor=COLORS["bg_dark"],
        font=dict(color=COLORS["text_main"], family=FONT_BODY),
        height=480,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.07, xanchor="right", x=1.0),
        margin=dict(l=60, r=25, t=115, b=50),
    )

    real_laps = pack.get("real_lap_times", np.array([]))
    fig_hist = None
    if len(real_laps) >= 5:
        counts, edges = np.histogram(real_laps, bins=24)
        centers = 0.5 * (edges[:-1] + edges[1:])
        widths = np.diff(edges) * 0.94
        real_med_val = float(pack["real_median_lap_s"])
        bar_fills = [
            "rgba(56, 189, 248, 0.42)" if c <= real_med_val else "rgba(245, 158, 11, 0.34)"
            for c in centers
        ]
        bar_lines = [
            "rgba(56, 189, 248, 0.85)" if c <= real_med_val else "rgba(245, 158, 11, 0.78)"
            for c in centers
        ]

        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Bar(
                x=centers,
                y=counts,
                width=widths,
                name="F1 2026",
                marker=dict(color=bar_fills, line=dict(color=bar_lines, width=1.2)),
                hovertemplate=t["g4_hover"],
            )
        )
        fig_hist.add_vline(
            x=pack["real_median_lap_s"],
            line_dash="dash",
            line_color=COLORS["warn_amber"],
            line_width=2.2,
            annotation_text=t["g4_med_ann"].format(t=format_lap_time(pack["real_median_lap_s"])),
            annotation_position="top",
            annotation_yshift=4,
            annotation_font=dict(color=COLORS["warn_amber"], size=11, family=FONT_BODY),
            annotation_bgcolor="rgba(11, 15, 23, 0.88)",
            annotation_bordercolor="rgba(245, 158, 11, 0.50)",
            annotation_borderpad=4,
        )
        fig_hist.add_vline(
            x=res_sac["mean_lap_s"],
            line_color=COLORS["tele_cyan"],
            line_width=2.8,
            annotation_text=f"SAC ({format_lap_time(res_sac['mean_lap_s'])})",
            annotation_position="top left",
            annotation_xshift=-6,
            annotation_yshift=-26,
            annotation_font=dict(color=COLORS["tele_cyan"], size=11, family=FONT_BODY),
            annotation_bgcolor="rgba(11, 15, 23, 0.88)",
            annotation_bordercolor="rgba(56, 189, 248, 0.55)",
            annotation_borderpad=4,
        )
        fig_hist.add_vline(
            x=res_eco["mean_lap_s"],
            line_dash="dot",
            line_color=COLORS["ers_green"],
            line_width=2.2,
            annotation_text=f"Eco ({format_lap_time(res_eco['mean_lap_s'])})",
            annotation_position="top right",
            annotation_xshift=6,
            annotation_yshift=-26,
            annotation_font=dict(color=COLORS["ers_green"], size=11, family=FONT_BODY),
            annotation_bgcolor="rgba(11, 15, 23, 0.88)",
            annotation_bordercolor="rgba(0, 230, 118, 0.50)",
            annotation_borderpad=4,
        )
        fig_hist.update_layout(
            title=dict(
                text=t["g4_title"].format(n=len(real_laps), gp_name=gp_name),
                y=0.95,
                font=dict(color=COLORS["text_main"], size=19, family=FONT_DISPLAY),
            ),
            xaxis=dict(title=t["g4_xaxis"], gridcolor="rgba(255,255,255,0.05)"),
            yaxis=dict(title=t["g4_yaxis"], gridcolor="rgba(255,255,255,0.06)"),
            paper_bgcolor=COLORS["bg_panel"],
            plot_bgcolor=COLORS["bg_dark"],
            font=dict(color=COLORS["text_main"], family=FONT_BODY),
            height=420,
            showlegend=False,
            margin=dict(l=60, r=25, t=90, b=50),
        )

    return fig_speed, fig_hist


# 8. Pestañas de análisis (100 % enfocadas a la simulación actual)
tab_lap, tab_pu, tab_race, tab_real = st.tabs(
    [t["tab_lap"], t["tab_pu"], t["tab_race"], t["tab_real"]]
)

with tab_lap:
    st.caption(t["cap_lap"])
    fig_lap = plot_full_lap_plotly(res_sac, res_eco, gp_name, custom_power_kw, t)
    st.plotly_chart(fig_lap, use_container_width=True)

with tab_pu:
    st.caption(t["cap_pu"].format(gp_name=gp_name))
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
        lang=lang,
    )
    components.html(pu_html, height=680, scrolling=True)

with tab_race:
    st.caption(t["cap_race"])
    fig_race = plot_race_evolution_plotly(res_sac, res_eco, res_atk, gp_name, t)
    st.plotly_chart(fig_race, use_container_width=True)

    st.markdown(t["tbl_heading"].format(gp_name=gp_name, n_laps=n_laps))
    col_delta = t["tbl_col_delta"]
    col_dep = t["tbl_col_dep"]
    col_soc_mean = t["tbl_col_soc_mean"]
    col_soc_end = t["tbl_col_soc_end"].format(n_laps=n_laps)
    col_smooth = t["tbl_col_smooth"]
    df_summary = pd.DataFrame(
        [
            {
                t["tbl_col_strat"]: t["tbl_row_sac"],
                t["tbl_col_pace"]: format_lap_time(res_sac["mean_lap_s"]),
                col_delta: round(res_sac["mean_lap_s"] - res_eco["mean_lap_s"], 3),
                t["tbl_col_gain"]: format_race_delta((res_sac["mean_lap_s"] - res_eco["mean_lap_s"]) * n_laps),
                col_dep: round((res_sac["depleted_steps"] / total_steps) * 100.0, 2),
                col_soc_mean: round(res_sac["soc_mean_mj"], 2),
                col_soc_end: round(res_sac["soc_last_mj"], 2),
                col_smooth: round(res_sac["smoothness_kw"], 1),
            },
            {
                t["tbl_col_strat"]: t["tbl_row_eco"],
                t["tbl_col_pace"]: format_lap_time(res_eco["mean_lap_s"]),
                col_delta: 0.0,
                t["tbl_col_gain"]: "0.0 s",
                col_dep: round((res_eco["depleted_steps"] / total_steps) * 100.0, 2),
                col_soc_mean: round(res_eco["soc_mean_mj"], 2),
                col_soc_end: round(res_eco["soc_last_mj"], 2),
                col_smooth: round(res_eco["smoothness_kw"], 1),
            },
            {
                t["tbl_col_strat"]: t["tbl_row_atk"],
                t["tbl_col_pace"]: format_lap_time(res_atk["mean_lap_s"]),
                col_delta: round(res_atk["mean_lap_s"] - res_eco["mean_lap_s"], 3),
                t["tbl_col_gain"]: format_race_delta((res_atk["mean_lap_s"] - res_eco["mean_lap_s"]) * n_laps),
                col_dep: round((res_atk["depleted_steps"] / total_steps) * 100.0, 2),
                col_soc_mean: round(res_atk["soc_mean_mj"], 2),
                col_soc_end: round(res_atk["soc_last_mj"], 2),
                col_smooth: round(res_atk["smoothness_kw"], 1),
            },
        ]
    )
    st.dataframe(
        df_summary,
        use_container_width=True,
        hide_index=True,
        column_config={
            col_delta: st.column_config.NumberColumn(format="%+.3f s"),
            col_dep: st.column_config.NumberColumn(format="%.2f %%"),
            col_soc_mean: st.column_config.NumberColumn(format="%.2f MJ"),
            col_soc_end: st.column_config.NumberColumn(format="%.2f MJ"),
            col_smooth: st.column_config.NumberColumn(format="%.1f kW"),
        },
    )

with tab_real:
    st.caption(t["cap_real"].format(gp_name=gp_name))
    v_sim = res_sac["last_lap_speed_kmh"]
    v_real = pack["speed_mean"]
    corr_v = float(np.corrcoef(v_sim, v_real)[0, 1]) if len(v_sim) > 2 else float("nan")
    mae_v = float(np.mean(np.abs(v_sim - v_real)))
    real_med = pack.get("real_median_lap_s", float("nan"))
    real_p10 = pack.get("real_p10_lap_s", float("nan"))

    if np.isfinite(real_med) and real_med > 0:
        err_med_pct = ((res_sac["mean_lap_s"] - real_med) / real_med) * 100.0
        med_val = format_lap_time(real_med)
        med_sub = t["val_med_sub"].format(err=err_med_pct)
    else:
        med_val, med_sub = t["nd"], t["val_no_data"]

    if np.isfinite(real_p10) and real_p10 > 0:
        err_p10_pct = ((res_sac["mean_lap_s"] - real_p10) / real_p10) * 100.0
        p10_val = format_lap_time(real_p10)
        p10_sub = t["val_p10_sub"].format(err=err_p10_pct)
    else:
        p10_val, p10_sub = t["nd"], t["val_no_data"]

    render_kpi_grid(
        [
            {
                "label": t["val_med_lbl"],
                "value": med_val,
                "sub": med_sub,
                "tooltip": t["val_med_tip"],
            },
            {
                "label": t["val_p10_lbl"],
                "value": p10_val,
                "sub": p10_sub,
                "tooltip": t["val_p10_tip"],
            },
            {
                "label": t["val_corr_lbl"],
                "value": f"{corr_v:.4f}",
                "sub": t["val_corr_sub"],
                "tooltip": t["val_corr_tip"],
                "card_cls": "accent-green",
            },
            {
                "label": t["val_mae_lbl"],
                "value": f"{mae_v:.1f} km/h",
                "sub": t["val_mae_sub"].format(session=session_label),
                "tooltip": t["val_mae_tip"],
            },
        ]
    )

    fig_speed_real, fig_hist_real = plot_real_validation_plotly(res_sac, res_eco, pack, gp_name, t)
    st.plotly_chart(fig_speed_real, use_container_width=True)
    if fig_hist_real is not None:
        st.plotly_chart(fig_hist_real, use_container_width=True)
    else:
        st.info(t["g4_no_hist"])

    with st.expander(t["val_exp_title"], expanded=False):
        st.markdown(t["val_exp_md"])
