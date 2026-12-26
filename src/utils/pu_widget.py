"""Widget HTML/SVG animado de la Unidad de Potencia F1 2026 conectado a telemetría real."""

import json

from src.utils.i18n import get_texts


def build_pu_animation_html(
    dist_m: list[float],
    speed_kmh: list[float],
    p_kw: list[float],
    soc_mj: list[float],
    is_braking: list[bool],
    gp_name: str,
    soc_max_mj: float = 4.0,
    ice_power_kw: float = 400.0,
    track_x: list[float] | None = None,
    track_y: list[float] | None = None,
    lang: str = "es",
) -> str:
    """Genera un reproductor HTML/SVG/JS interactivo del monoplaza F1 2026.

    Reutiliza el diagrama SVG animado de la presentación (ICE V6 + pistones + turbo +
    MGU-K + batería ES + discos de freno) y lo sincroniza micro-sector a micro-sector
    con la vuelta simulada por el agente SAC y el mapa real 2D del circuito.

    Args:
        dist_m (list[float]): Distancia acumulada por micro-sector (m).
        speed_kmh (list[float]): Velocidad simulada por micro-sector (km/h).
        p_kw (list[float]): Potencia MGU-K aplicada por micro-sector (kW).
        soc_mj (list[float]): Estado de carga de batería por micro-sector (MJ).
        is_braking (list[bool]): Indicador de zona de frenada por micro-sector.
        gp_name (str): Nombre oficial del Gran Premio.
        soc_max_mj (float, optional): Capacidad máxima de la batería (MJ). Por defecto ``4.0``.
        ice_power_kw (float, optional): Potencia máxima del motor térmico ICE (kW).
            Por defecto ``400.0``.
        track_x (list[float] | None, optional): Coordenadas X normalizadas del trazado real.
        track_y (list[float] | None, optional): Coordenadas Y normalizadas del trazado real.
        lang (str, optional): Idioma de la interfaz del reproductor (``"es"`` o ``"en"``).
            Por defecto ``"es"``.

    Returns:
        str: Documento HTML autocontenido listo para ``streamlit.components.v1.html``.
    """
    html_lang = "en" if str(lang).lower().startswith("en") else "es"
    t = get_texts(html_lang)
    i18n_js = json.dumps(
        {
            "finish": t["pu_finish"],
            "pause": t["pu_pause"],
            "play": t["pu_play"],
            "mode_brk": t["pu_mode_brk"],
            "mode_clip": t["pu_mode_clip"],
            "mode_dep": t["pu_mode_dep"],
            "mode_ice": t["pu_mode_ice"],
        }
    )
    payload = json.dumps(
        {
            "dist": [round(float(x), 1) for x in dist_m],
            "speed": [round(float(x), 1) for x in speed_kmh],
            "p_kw": [round(float(x), 1) for x in p_kw],
            "soc": [round(float(x), 3) for x in soc_mj],
            "brk": [bool(x) for x in is_braking],
            "soc_max": float(soc_max_mj),
            "gp": gp_name,
            "tx": [round(float(v), 4) for v in track_x] if track_x else [],
            "ty": [round(float(v), 4) for v in track_y] if track_y else [],
        }
    )

    return f"""<!DOCTYPE html>
<html lang="{html_lang}">
<head>
<meta charset="UTF-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Chakra+Petch:wght@600;700&family=Inter:wght@400;500;600;700&family=Oxanium:wght@500;600;700;800&display=swap" rel="stylesheet" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #121826;
    color: #f1f5f9;
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    padding: 16px;
  }}
  .wrap {{
    background: #0b0f17;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 16px 20px;
  }}
  .top-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
  }}
  .mode-pill {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 14px;
    border-radius: 20px;
    font-family: "Oxanium", "Consolas", monospace;
    font-size: 0.85rem;
    font-weight: 700;
    background: rgba(0, 230, 118, 0.14);
    border: 1px solid #00e676;
    color: #00e676;
    transition: all 0.2s ease;
  }}
  .mode-pill.ice-only {{
    background: rgba(225, 6, 0, 0.16);
    border-color: #e10600;
    color: #ff6b63;
  }}
  .mode-pill.clipping {{
    background: rgba(245, 158, 11, 0.16);
    border-color: #f59e0b;
    color: #fbbf24;
  }}
  .mode-pill.braking {{
    background: rgba(56, 189, 248, 0.16);
    border-color: #38bdf8;
    color: #38bdf8;
  }}
  .telemetry-strip {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 12px;
  }}
  .t-box {{
    background: #161e2e;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 8px;
    padding: 8px 12px;
    font-family: "Oxanium", "Consolas", monospace;
  }}
  .t-lbl {{ font-size: 0.72rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em; }}
  .t-val {{ font-size: 1.15rem; font-weight: 800; color: #f1f5f9; margin-top: 2px; }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 10px;
    margin-top: 8px;
  }}
  .lap-strip {{
    display: flex;
    width: 100%;
    height: 10px;
    border-radius: 5px;
    overflow: hidden;
    background: #161e2e;
    margin-top: 8px;
    border: 1px solid rgba(255,255,255,0.08);
  }}
  .lap-seg {{
    flex: 1;
    height: 100%;
    opacity: 0.45;
    transition: opacity 0.15s;
  }}
  .lap-seg.active {{
    opacity: 1;
    box-shadow: 0 0 6px #ffffff;
  }}
  .stage-grid {{
    display: grid;
    grid-template-columns: minmax(0, 1.58fr) minmax(0, 1fr);
    gap: 14px;
    align-items: stretch;
    margin-bottom: 10px;
  }}
  @media (max-width: 900px) {{
    .stage-grid {{
      grid-template-columns: 1fr;
    }}
  }}
  @media (max-width: 640px) {{
    body {{
      padding: 8px;
    }}
    .wrap {{
      padding: 12px;
    }}
    .telemetry-strip {{
      grid-template-columns: repeat(2, 1fr);
      gap: 8px;
    }}
    .t-box {{
      padding: 7px 10px;
    }}
    .t-val {{
      font-size: 1.02rem;
    }}
    .mode-pill {{
      font-size: 0.75rem;
      padding: 5px 10px;
    }}
    .btn {{
      padding: 6px 12px;
      font-size: 0.80rem;
      min-width: 82px;
    }}
    #puSvg {{
      max-height: 250px !important;
    }}
    #trackSvg {{
      max-height: 240px !important;
    }}
  }}
  .car-panel {{
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 12px 10px;
    background: #101624;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
  }}
  .map-panel {{
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    padding: 12px 14px 10px 14px;
    background: #101624;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
  }}
  .map-head {{
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 6px;
    margin-bottom: 6px;
    font-family: "Oxanium", "Consolas", monospace;
    font-size: 0.74rem;
    color: #94a3b8;
  }}
  .map-legend {{
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    font-size: 0.72rem;
  }}
  .dot {{
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 4px;
  }}
  @keyframes carPulse {{
    0%, 100% {{ r: 11; opacity: 0.38; }}
    50% {{ r: 18; opacity: 0.10; }}
  }}
  .car-halo {{ animation: carPulse 1.2s ease-in-out infinite; }}
  .btn {{
    background: #e10600;
    color: #fff;
    border: none;
    border-radius: 6px;
    padding: 7px 16px;
    font-weight: 700;
    font-size: 0.85rem;
    cursor: pointer;
    min-width: 96px;
  }}
  .btn:hover {{ background: #ff1e17; }}
  .btn-sec {{
    background: #161e2e;
    color: #cbd5e1;
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 6px;
    padding: 6px 10px;
    font-family: "Oxanium", "Consolas", monospace;
    font-size: 0.8rem;
    cursor: pointer;
  }}
  .btn-sec.active {{
    border-color: #38bdf8;
    color: #38bdf8;
  }}
  input[type="range"] {{
    flex: 1;
    accent-color: #e10600;
    cursor: pointer;
  }}

  /* Animaciones SVG Unidad de Potencia F1 2026 */
  @keyframes puFlowFwd {{ from {{ stroke-dashoffset: 28; }} to {{ stroke-dashoffset: 0; }} }}
  @keyframes puFlowRev {{ from {{ stroke-dashoffset: 0; }} to {{ stroke-dashoffset: 28; }} }}
  @keyframes puSpin {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
  @keyframes pistonTop {{ 0%, 100% {{ transform: translateY(-4px); }} 50% {{ transform: translateY(5px); }} }}
  @keyframes pistonBot {{ 0%, 100% {{ transform: translateY(4px); }} 50% {{ transform: translateY(-5px); }} }}
  @keyframes sparkFire {{ 0%, 12% {{ opacity: 1; }} 25%, 100% {{ opacity: 0.06; }} }}
  @keyframes tireRoll {{ from {{ stroke-dashoffset: 0; }} to {{ stroke-dashoffset: 18; }} }}

  .pu-svg .flow-ice {{ stroke-dasharray: 8 6; animation: puFlowFwd 0.55s linear infinite; transition: opacity 0.2s; }}
  .pu-svg .flow-elec {{ stroke-dasharray: 8 6; stroke: #00e676; animation: puFlowFwd 0.5s linear infinite; transition: stroke 0.2s; }}
  .pu-svg .flow-axle {{ stroke-dasharray: 8 6; stroke: #00e676; animation: puFlowFwd 0.45s linear infinite; transition: stroke 0.2s; }}
  .pu-svg .pu-spin {{ transform-box: fill-box; transform-origin: center; animation: puSpin 0.85s linear infinite; }}
  .pu-svg .pu-spin-fast {{ transform-box: fill-box; transform-origin: center; animation: puSpin 0.55s linear infinite; }}
  .pu-svg .tire-tread {{ stroke-dasharray: 5 5; animation: tireRoll 0.28s linear infinite; }}
  .pu-svg .brake-disc {{ opacity: 0.15; transition: opacity 0.2s; }}
  .pu-svg .es-fill-bar {{ transition: width 0.12s linear, fill 0.2s; }}

  .pu-svg .p-top-1 {{ animation: pistonTop 0.72s ease-in-out 0.00s infinite; }}
  .pu-svg .p-bot-1 {{ animation: pistonBot 0.72s ease-in-out 0.12s infinite; }}
  .pu-svg .p-top-2 {{ animation: pistonTop 0.72s ease-in-out 0.24s infinite; }}
  .pu-svg .p-bot-2 {{ animation: pistonBot 0.72s ease-in-out 0.36s infinite; }}
  .pu-svg .p-top-3 {{ animation: pistonTop 0.72s ease-in-out 0.48s infinite; }}
  .pu-svg .p-bot-3 {{ animation: pistonBot 0.72s ease-in-out 0.60s infinite; }}
  .pu-svg .sp-1 {{ animation: sparkFire 0.72s linear 0.00s infinite; }}
  .pu-svg .sp-2 {{ animation: sparkFire 0.72s linear 0.12s infinite; }}
  .pu-svg .sp-3 {{ animation: sparkFire 0.72s linear 0.24s infinite; }}
  .pu-svg .sp-4 {{ animation: sparkFire 0.72s linear 0.36s infinite; }}
  .pu-svg .sp-5 {{ animation: sparkFire 0.72s linear 0.48s infinite; }}
  .pu-svg .sp-6 {{ animation: sparkFire 0.72s linear 0.60s infinite; }}

  .pu-svg.ice-only .flow-ice {{ opacity: 1; animation-duration: 0.45s; }}
  .pu-svg.ice-only .flow-elec {{ stroke: #64748b; opacity: 0.2; animation: none; }}
  .pu-svg.ice-only .flow-axle {{ stroke: #e10600; animation: puFlowFwd 0.5s linear infinite; }}
  .pu-svg.ice-only .pu-spin-fast {{ animation-duration: 3.0s; opacity: 0.4; }}

  .pu-svg.clipping .flow-ice {{ opacity: 0.9; animation-duration: 0.55s; }}
  .pu-svg.clipping .flow-elec {{ stroke: #f59e0b; animation: puFlowRev 0.95s linear infinite; }}
  .pu-svg.clipping .flow-axle {{ stroke: #f59e0b; animation: puFlowFwd 0.6s linear infinite; }}
  .pu-svg.clipping .pu-spin-fast {{ animation-direction: reverse; animation-duration: 1.1s; }}

  @keyframes ersLightBlink {{ 0%, 49% {{ opacity: 1; }} 50%, 100% {{ opacity: 0.15; }} }}
  .pu-svg .ers-rear-light {{ opacity: 0.12; transition: opacity 0.2s; }}
  .pu-svg.clipping .ers-rear-light,
  .pu-svg.braking .ers-rear-light {{ opacity: 1; animation: ersLightBlink 0.36s linear infinite; }}

  .pu-svg.braking .flow-ice {{ opacity: 0.16; animation-duration: 1.8s; }}
  .pu-svg.braking .flow-elec {{ stroke: #38bdf8; animation: puFlowRev 0.5s linear infinite; }}
  .pu-svg.braking .flow-axle {{ stroke: #38bdf8; animation: puFlowRev 0.5s linear infinite; }}
  .pu-svg.braking .pu-spin {{ animation-duration: 2.2s; }}
  .pu-svg.braking .pu-spin-fast {{ animation-direction: reverse; animation-duration: 0.65s; }}
  .pu-svg.braking .tire-tread {{ animation-duration: 0.85s; }}
  .pu-svg.braking .brake-disc {{ opacity: 0.95; }}
  .pu-svg.braking .sp-1, .pu-svg.braking .sp-2, .pu-svg.braking .sp-3,
  .pu-svg.braking .sp-4, .pu-svg.braking .sp-5, .pu-svg.braking .sp-6 {{ opacity: 0.04; animation: none; }}
  .pu-svg .mguk-stroke {{ stroke: #00e676; transition: stroke 0.2s; }}
  .pu-svg .mguk-fill {{ fill: #00e676; transition: fill 0.2s; }}
  .pu-svg.braking .mguk-stroke {{ stroke: #38bdf8; }}
  .pu-svg.braking .mguk-fill {{ fill: #38bdf8; }}
  .pu-svg.clipping .mguk-stroke {{ stroke: #f59e0b; }}
  .pu-svg.clipping .mguk-fill {{ fill: #f59e0b; }}
  .pu-svg.ice-only .mguk-stroke {{ stroke: #64748b; }}
  .pu-svg.ice-only .mguk-fill {{ fill: #94a3b8; }}
  .speed-group {{
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="top-row">
    <div id="modePill" class="mode-pill">{t['pu_mode_dep']}0 kW)</div>
    <div class="speed-group">
      <button class="btn-sec" data-speed="1">{t['pu_1x']}</button>
      <button class="btn-sec active" data-speed="2">2x</button>
      <button class="btn-sec" data-speed="4">4x</button>
    </div>
  </div>

  <div class="telemetry-strip">
    <div class="t-box"><div class="t-lbl">{t['pu_dist']}</div><div id="valDist" class="t-val">0 m</div></div>
    <div class="t-box"><div class="t-lbl">{t['pu_speed']}</div><div id="valSpeed" class="t-val" style="color:#38bdf8;">0 km/h</div></div>
    <div class="t-box"><div class="t-lbl">{t['pu_mguk']}</div><div id="valKw" class="t-val" style="color:#00e676;">0 kW</div></div>
    <div class="t-box"><div class="t-lbl">{t['pu_soc']}</div><div id="valSoc" class="t-val" style="color:#f59e0b;">2.00 MJ</div></div>
  </div>

  <div id="stageGrid" class="stage-grid">
    <div class="car-panel">
      <svg id="puSvg" class="pu-svg" viewBox="-50 24 842 302" style="width:100%; height:auto; max-height:390px; display:block; margin:0 auto;" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <filter id="glowGreen" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="2.6" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
      <filter id="glowRed" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="3.0" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
      <filter id="glowCyan" x="-30%" y="-30%" width="160%" height="160%"><feGaussianBlur stdDeviation="2.4" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
      <linearGradient id="carbonBody" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stop-color="#1e293b" stop-opacity="0.82" />
        <stop offset="35%" stop-color="#0f172a" stop-opacity="0.86" />
        <stop offset="70%" stop-color="#141c2c" stop-opacity="0.88" />
        <stop offset="100%" stop-color="#1e293b" stop-opacity="0.80" />
      </linearGradient>
      <linearGradient id="wingGrad" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stop-color="#334155" stop-opacity="0.9" />
        <stop offset="100%" stop-color="#0f172a" stop-opacity="0.92" />
      </linearGradient>
      <linearGradient id="tireGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#1e2430" />
        <stop offset="50%" stop-color="#070a0f" />
        <stop offset="100%" stop-color="#1e2430" />
      </linearGradient>
      <linearGradient id="floorGrad" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stop-color="#0b111d" stop-opacity="0.75" />
        <stop offset="100%" stop-color="#172033" stop-opacity="0.75" />
      </linearGradient>
      <linearGradient id="iceBlockGrad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="#1e293b" />
        <stop offset="50%" stop-color="#0d131f" />
        <stop offset="100%" stop-color="#1e293b" />
      </linearGradient>
      <linearGradient id="pistonMetal" x1="0" y1="0" x2="1" y2="0">
        <stop offset="0%" stop-color="#94a3b8" />
        <stop offset="50%" stop-color="#f8fafc" />
        <stop offset="100%" stop-color="#64748b" />
      </linearGradient>
      <radialGradient id="sparkGlow" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="#ffffff" stop-opacity="1" />
        <stop offset="45%" stop-color="#fbbf24" stop-opacity="0.95" />
        <stop offset="100%" stop-color="#e10600" stop-opacity="0" />
      </radialGradient>
      <pattern id="carbonWeave" width="6" height="6" patternUnits="userSpaceOnUse">
        <rect width="6" height="6" fill="transparent" />
        <path d="M 0 3 L 3 0 L 6 3 L 3 6 Z" fill="rgba(255,255,255,0.025)" />
      </pattern>
    </defs>

    <!-- SUELO AERODINÁMICO (Floor + Venturi edges + Difusor trasero) -->
    <path d="M 298 104 L 576 96 L 622 108 L 650 124 L 678 134 L 678 216 L 650 226 L 622 242 L 576 254 L 298 246 L 284 220 L 284 130 Z"
          fill="url(#floorGrad)" stroke="rgba(148,163,184,0.28)" stroke-width="1.3" />
    <path d="M 298 104 L 576 96 L 622 108 L 650 124 L 678 134 L 678 216 L 650 226 L 622 242 L 576 254 L 298 246 L 284 220 L 284 130 Z"
          fill="url(#carbonWeave)" />
    <path d="M 304 106 L 570 99" stroke="rgba(225,6,0,0.45)" stroke-width="1.6" />
    <path d="M 304 244 L 570 251" stroke="rgba(225,6,0,0.45)" stroke-width="1.6" />

    <!-- ALERÓN DELANTERO MULTI-PLANO F1 2026 (adelantado en un morro más largo) -->
    <g>
      <path d="M -32 154 C -18 122, -6 86, 8 72 L 40 75 C 30 102, 22 134, 20 156 L 20 194 C 22 216, 30 248, 40 275 L 8 278 C -6 264, -18 228, -32 196 Z"
            fill="url(#wingGrad)" stroke="rgba(203,213,225,0.55)" stroke-width="1.4" />
      <path d="M -8 154 C 0 126, 8 96, 19 75" fill="none" stroke="rgba(226,232,240,0.38)" stroke-width="1.2" />
      <path d="M 6 155 C 13 128, 20 100, 29 77" fill="none" stroke="rgba(226,232,240,0.32)" stroke-width="1.1" />
      <path d="M -8 196 C 0 224, 8 254, 19 275" fill="none" stroke="rgba(226,232,240,0.38)" stroke-width="1.2" />
      <path d="M 6 195 C 13 222, 20 250, 29 273" fill="none" stroke="rgba(226,232,240,0.32)" stroke-width="1.1" />
      <path d="M -16 118 L 22 112" stroke="rgba(225,6,0,0.65)" stroke-width="1.5" />
      <path d="M -16 232 L 22 238" stroke="rgba(225,6,0,0.65)" stroke-width="1.5" />
      <path d="M 2 68 L 44 71 Q 50 74, 44 78 L 2 75 Z" fill="#e10600" stroke="rgba(255,255,255,0.45)" stroke-width="0.9" />
      <path d="M 2 282 L 44 279 Q 50 276, 44 272 L 2 275 Z" fill="#e10600" stroke="rgba(255,255,255,0.45)" stroke-width="0.9" />
    </g>

    <!-- SUSPENSIÓN DELANTERA (Double wishbone + pushrod hacia el monocasco) -->
    <g stroke="#64748b" stroke-linecap="round">
      <line x1="94" y1="86" x2="136" y2="155" stroke-width="3.0" />
      <line x1="128" y1="86" x2="176" y2="151" stroke-width="2.6" />
      <line x1="112" y1="88" x2="156" y2="155" stroke-width="1.6" stroke="#94a3b8" />
      <line x1="94" y1="264" x2="136" y2="195" stroke-width="3.0" />
      <line x1="128" y1="264" x2="176" y2="199" stroke-width="2.6" />
      <line x1="112" y1="262" x2="156" y2="195" stroke-width="1.6" stroke="#94a3b8" />
    </g>

    <!-- SUSPENSIÓN TRASERA (Double wishbone + pullrod) -->
    <g stroke="#64748b" stroke-linecap="round">
      <line x1="636" y1="82" x2="600" y2="152" stroke-width="3.0" />
      <line x1="678" y1="82" x2="696" y2="160" stroke-width="2.6" />
      <line x1="636" y1="268" x2="600" y2="198" stroke-width="3.0" />
      <line x1="678" y1="268" x2="696" y2="190" stroke-width="2.6" />
    </g>

    <!-- CARROCERÍA MONOPLAZA F1 2026 (Morro largo estilizado + Pontones + Coke-bottle) -->
    <path d="M -40 171
             C -8 163, 74 157, 176 151
             L 286 146
             C 294 126, 304 112, 326 110
             C 368 106, 446 108, 504 118
             C 544 126, 572 142, 606 150
             L 694 162
             Q 716 168, 718 175
             Q 716 182, 694 188
             L 606 200
             C 572 208, 544 224, 504 232
             C 446 242, 368 244, 326 240
             C 304 238, 294 224, 286 204
             L 176 199
             C 74 193, -8 187, -40 179 Z"
          fill="url(#carbonBody)" stroke="rgba(226,232,240,0.52)" stroke-width="1.8" />
    <!-- Línea central del morro + brillo aerodinámico en pontones -->
    <line x1="-26" y1="175" x2="210" y2="175" stroke="rgba(255,255,255,0.08)" stroke-width="1.2" />
    <path d="M 306 116 C 356 112, 438 115, 504 126" fill="none" stroke="rgba(225,6,0,0.65)" stroke-width="2.0" />
    <path d="M 306 234 C 356 238, 438 235, 504 224" fill="none" stroke="rgba(225,6,0,0.65)" stroke-width="2.0" />
    <path d="M 302 115 L 298 144" stroke="#38bdf8" stroke-width="2.4" opacity="0.65" />
    <path d="M 302 235 L 298 206" stroke="#38bdf8" stroke-width="2.4" opacity="0.65" />
    <!-- Branquias de refrigeración en pontones -->
    <g stroke="rgba(148,163,184,0.3)" stroke-width="1.3">
      <line x1="366" y1="115" x2="372" y2="122" /><line x1="378" y1="115" x2="384" y2="122" /><line x1="390" y1="115" x2="396" y2="122" />
      <line x1="366" y1="235" x2="372" y2="228" /><line x1="378" y1="235" x2="384" y2="228" /><line x1="390" y1="235" x2="396" y2="228" />
    </g>

    <!-- COCKPIT + CASCO DEL PILOTO + HALO + T-CAM (detrás del eje delantero, posición real) -->
    <ellipse cx="256" cy="175" rx="34" ry="16" fill="#070a10" stroke="rgba(148,163,184,0.42)" stroke-width="1.3" />
    <ellipse cx="262" cy="175" rx="11" ry="9.5" fill="#e10600" stroke="#f8fafc" stroke-width="1.2" />
    <path d="M 253 169 Q 249 175, 253 181" fill="none" stroke="#38bdf8" stroke-width="2.4" stroke-linecap="round" />
    <path d="M 222 175 L 246 175 M 244 175 C 252 158, 274 158, 286 164 M 244 175 C 252 192, 274 192, 286 186"
          fill="none" stroke="#cbd5e1" stroke-width="2.8" stroke-linecap="round" />
    <rect x="286" y="166" width="5" height="18" rx="1.5" fill="#f59e0b" opacity="0.85" />

    <!-- ALERÓN TRASERO 2026 (Active Aero) + LUZ FIA TRASERA ERS -->
    <g>
      <rect x="730" y="102" width="44" height="146" rx="5" fill="url(#wingGrad)" stroke="rgba(203,213,225,0.58)" stroke-width="1.5" />
      <line x1="756" y1="102" x2="756" y2="248" stroke="rgba(225,6,0,0.7)" stroke-width="2.2" />
      <line x1="744" y1="104" x2="744" y2="246" stroke="rgba(226,232,240,0.28)" stroke-width="1.2" />
      <rect x="724" y="96" width="56" height="8" rx="3" fill="#e10600" stroke="rgba(255,255,255,0.4)" stroke-width="0.9" />
      <rect x="724" y="246" width="56" height="8" rx="3" fill="#e10600" stroke="rgba(255,255,255,0.4)" stroke-width="0.9" />
      <rect x="726" y="170" width="22" height="10" rx="2" fill="#1e293b" stroke="#94a3b8" stroke-width="1" />
      <rect x="774" y="167" width="6" height="16" rx="2" fill="#ff1e17" class="ers-rear-light" filter="url(#glowRed)" />
    </g>

    <!-- NEUMÁTICOS DELANTEROS PIRELLI + DISCOS DE FRENO -->
    <g>
      <rect x="72" y="44" width="76" height="40" rx="11" fill="url(#tireGrad)" stroke="#475569" stroke-width="2" />
      <rect x="77" y="48" width="66" height="32" rx="8" fill="none" stroke="rgba(225,6,0,0.55)" stroke-width="1.2" />
      <line x1="84" y1="64" x2="136" y2="64" stroke="#64748b" stroke-width="2.4" class="tire-tread" />
      <rect x="96" y="84" width="28" height="6" rx="2" fill="#ff3b00" class="brake-disc" filter="url(#glowRed)" />

      <rect x="72" y="266" width="76" height="40" rx="11" fill="url(#tireGrad)" stroke="#475569" stroke-width="2" />
      <rect x="77" y="270" width="66" height="32" rx="8" fill="none" stroke="rgba(225,6,0,0.55)" stroke-width="1.2" />
      <line x1="84" y1="286" x2="136" y2="286" stroke="#64748b" stroke-width="2.4" class="tire-tread" />
      <rect x="96" y="260" width="28" height="6" rx="2" fill="#ff3b00" class="brake-disc" filter="url(#glowRed)" />
    </g>

    <!-- NEUMÁTICOS TRASEROS PIRELLI + DISCOS DE FRENO -->
    <g>
      <rect x="616" y="34" width="84" height="48" rx="12" fill="url(#tireGrad)" stroke="#00e676" stroke-width="2" />
      <rect x="622" y="39" width="72" height="38" rx="9" fill="none" stroke="rgba(0,230,118,0.45)" stroke-width="1.2" />
      <line x1="630" y1="58" x2="686" y2="58" stroke="#00e676" stroke-width="2.6" class="tire-tread" />
      <rect x="644" y="82" width="28" height="6" rx="2" fill="#ff3b00" class="brake-disc" filter="url(#glowRed)" />

      <rect x="616" y="268" width="84" height="48" rx="12" fill="url(#tireGrad)" stroke="#00e676" stroke-width="2" />
      <rect x="622" y="273" width="72" height="38" rx="9" fill="none" stroke="rgba(0,230,118,0.45)" stroke-width="1.2" />
      <line x1="630" y1="292" x2="686" y2="292" stroke="#00e676" stroke-width="2.6" class="tire-tread" />
      <rect x="644" y="262" width="28" height="6" rx="2" fill="#ff3b00" class="brake-disc" filter="url(#glowRed)" />
    </g>

    <!-- PALIERES TRASEROS -->
    <line x1="658" y1="82" x2="658" y2="268" stroke="#475569" stroke-width="6.5" />
    <line x1="658" y1="175" x2="658" y2="84" stroke-width="3.6" class="flow-axle" filter="url(#glowGreen)" />
    <line x1="658" y1="175" x2="658" y2="266" stroke-width="3.6" class="flow-axle" filter="url(#glowGreen)" />

    <!-- BATERÍA ES (4.0 MJ) -->
    <rect x="308" y="147" width="74" height="56" rx="7" fill="#0d1522" stroke="#38bdf8" stroke-width="2" filter="url(#glowCyan)" />
    <rect x="315" y="157" width="60" height="36" rx="3" fill="rgba(56,189,248,0.12)" stroke="rgba(56,189,248,0.35)" />
    <rect id="esFillBar" class="es-fill-bar" x="317" y="159" width="28" height="32" rx="2" fill="#38bdf8" />
    <text x="345" y="137" text-anchor="middle" fill="#38bdf8" font-size="11.5" font-weight="700" font-family="Oxanium, Consolas, monospace">ES · 4.0 MJ</text>

    <!-- CABLE DE ALTA TENSIÓN ES <-> MGU-K -->
    <path d="M 345 203 L 345 273 L 476 273 L 476 257" fill="none" stroke-width="3.4" class="flow-elec" filter="url(#glowCyan)" />

    <!-- BLOQUE ICE V6 TURBO (Diseño técnico detallado con culatas, colectores 3-en-1, cigüeñal y pistones metálicos) -->
    <g>
      <!-- Colectores de escape 3-en-1 hacia el Turbo -->
      <path d="M 432 122 C 432 106, 514 106, 544 121" fill="none" stroke="#b45309" stroke-width="2.4" opacity="0.80" />
      <path d="M 470 122 C 474 110, 520 110, 544 124" fill="none" stroke="#d97706" stroke-width="2.4" opacity="0.85" />
      <path d="M 508 122 C 516 114, 530 116, 544 127" fill="none" stroke="#f59e0b" stroke-width="2.4" opacity="0.90" />

      <!-- Carcasa exterior mecanizada del V6 -->
      <rect x="404" y="119" width="134" height="112" rx="10" fill="url(#iceBlockGrad)" stroke="#e10600" stroke-width="1.8" />
      <!-- Bancadas superior e inferior (culatas) -->
      <rect x="410" y="123" width="122" height="44" rx="6" fill="rgba(15,23,42,0.85)" stroke="rgba(225,6,0,0.35)" stroke-width="1" />
      <rect x="410" y="183" width="122" height="44" rx="6" fill="rgba(15,23,42,0.85)" stroke="rgba(225,6,0,0.35)" stroke-width="1" />
      <!-- Tornillos de culata -->
      <g fill="#64748b">
        <circle cx="415" cy="127" r="1.5" /><circle cx="527" cy="127" r="1.5" />
        <circle cx="415" cy="223" r="1.5" /><circle cx="527" cy="223" r="1.5" />
      </g>

      <!-- Cigüeñal central con contrapesos -->
      <line x1="408" y1="175" x2="658" y2="175" stroke="#475569" stroke-width="6.5" />
      <rect x="427" y="170" width="10" height="10" rx="2" fill="#94a3b8" />
      <rect x="465" y="170" width="10" height="10" rx="2" fill="#94a3b8" />
      <rect x="503" y="170" width="10" height="10" rx="2" fill="#94a3b8" />
      <line x1="412" y1="175" x2="654" y2="175" stroke="#e10600" stroke-width="3.2" class="flow-ice" filter="url(#glowRed)" />

      <!-- Camisas de los 6 cilindros (con sombreado interno) -->
      <g fill="#06090f" stroke="rgba(225,6,0,0.55)" stroke-width="1.2">
        <rect x="420" y="127" width="24" height="36" rx="4" />
        <rect x="458" y="127" width="24" height="36" rx="4" />
        <rect x="496" y="127" width="24" height="36" rx="4" />
        <rect x="420" y="187" width="24" height="36" rx="4" />
        <rect x="458" y="187" width="24" height="36" rx="4" />
        <rect x="496" y="187" width="24" height="36" rx="4" />
      </g>

      <!-- Combustión radial en cámara (orden real V6: 1-4-2-5-3-6) -->
      <ellipse cx="432" cy="133" rx="10" ry="5.5" fill="url(#sparkGlow)" class="sp-1" />
      <ellipse cx="432" cy="217" rx="10" ry="5.5" fill="url(#sparkGlow)" class="sp-2" />
      <ellipse cx="470" cy="133" rx="10" ry="5.5" fill="url(#sparkGlow)" class="sp-3" />
      <ellipse cx="470" cy="217" rx="10" ry="5.5" fill="url(#sparkGlow)" class="sp-4" />
      <ellipse cx="508" cy="133" rx="10" ry="5.5" fill="url(#sparkGlow)" class="sp-5" />
      <ellipse cx="508" cy="217" rx="10" ry="5.5" fill="url(#sparkGlow)" class="sp-6" />

      <!-- 6 Pistones metálicos con aros de compresión, biela y bulón -->
      <g class="p-top-1">
        <line x1="432" y1="149" x2="432" y2="173" stroke="#94a3b8" stroke-width="3" stroke-linecap="round" />
        <rect x="423" y="137" width="18" height="14" rx="2.5" fill="url(#pistonMetal)" stroke="#e10600" stroke-width="1" />
        <line x1="424" y1="140" x2="440" y2="140" stroke="#e10600" stroke-width="1.2" />
        <circle cx="432" cy="146" r="2.2" fill="#1e293b" stroke="#cbd5e1" stroke-width="0.8" />
      </g>
      <g class="p-bot-1">
        <line x1="432" y1="177" x2="432" y2="201" stroke="#94a3b8" stroke-width="3" stroke-linecap="round" />
        <rect x="423" y="199" width="18" height="14" rx="2.5" fill="url(#pistonMetal)" stroke="#e10600" stroke-width="1" />
        <line x1="424" y1="210" x2="440" y2="210" stroke="#e10600" stroke-width="1.2" />
        <circle cx="432" cy="204" r="2.2" fill="#1e293b" stroke="#cbd5e1" stroke-width="0.8" />
      </g>
      <g class="p-top-2">
        <line x1="470" y1="149" x2="470" y2="173" stroke="#94a3b8" stroke-width="3" stroke-linecap="round" />
        <rect x="461" y="137" width="18" height="14" rx="2.5" fill="url(#pistonMetal)" stroke="#e10600" stroke-width="1" />
        <line x1="462" y1="140" x2="478" y2="140" stroke="#e10600" stroke-width="1.2" />
        <circle cx="470" cy="146" r="2.2" fill="#1e293b" stroke="#cbd5e1" stroke-width="0.8" />
      </g>
      <g class="p-bot-2">
        <line x1="470" y1="177" x2="470" y2="201" stroke="#94a3b8" stroke-width="3" stroke-linecap="round" />
        <rect x="461" y="199" width="18" height="14" rx="2.5" fill="url(#pistonMetal)" stroke="#e10600" stroke-width="1" />
        <line x1="462" y1="210" x2="478" y2="210" stroke="#e10600" stroke-width="1.2" />
        <circle cx="470" cy="204" r="2.2" fill="#1e293b" stroke="#cbd5e1" stroke-width="0.8" />
      </g>
      <g class="p-top-3">
        <line x1="508" y1="149" x2="508" y2="173" stroke="#94a3b8" stroke-width="3" stroke-linecap="round" />
        <rect x="499" y="137" width="18" height="14" rx="2.5" fill="url(#pistonMetal)" stroke="#e10600" stroke-width="1" />
        <line x1="500" y1="140" x2="516" y2="140" stroke="#e10600" stroke-width="1.2" />
        <circle cx="508" cy="146" r="2.2" fill="#1e293b" stroke="#cbd5e1" stroke-width="0.8" />
      </g>
      <g class="p-bot-3">
        <line x1="508" y1="177" x2="508" y2="201" stroke="#94a3b8" stroke-width="3" stroke-linecap="round" />
        <rect x="499" y="199" width="18" height="14" rx="2.5" fill="url(#pistonMetal)" stroke="#e10600" stroke-width="1" />
        <line x1="500" y1="210" x2="516" y2="210" stroke="#e10600" stroke-width="1.2" />
        <circle cx="508" cy="204" r="2.2" fill="#1e293b" stroke="#cbd5e1" stroke-width="0.8" />
      </g>

      <text x="462" y="90" text-anchor="middle" fill="#ff554d" font-size="11.5" font-weight="700" font-family="Oxanium, Consolas, monospace">ICE 1.6L V6 TURBO · ~{int(ice_power_kw)} kW</text>
    </g>

    <!-- TURBO (caracola con salida de escape trasera y rodete de álabes, sin solapar la caja) -->
    <g>
      <!-- Tubo de escape central saliendo del turbo hacia atrás -->
      <path d="M 564 118 L 622 126" fill="none" stroke="#94a3b8" stroke-width="4.2" stroke-linecap="round" opacity="0.75" />
      <path d="M 564 118 L 620 126" fill="none" stroke="#f59e0b" stroke-width="1.6" stroke-linecap="round" opacity="0.6" />
      <!-- Caracola exterior (voluta) -->
      <path d="M 544 124 A 13 13 0 1 1 558 139 L 548 139 C 544 139, 542 135, 544 124 Z"
            fill="#141c2c" stroke="#cbd5e1" stroke-width="1.8" />
      <circle cx="556" cy="126" r="11" fill="#090e17" stroke="#f59e0b" stroke-width="1.4" />
      <!-- Rodete giratorio -->
      <g class="pu-spin">
        <path d="M 556 118 Q 560 122, 556 126 Q 552 130, 556 134" fill="none" stroke="#f59e0b" stroke-width="1.7" />
        <path d="M 548 126 Q 552 122, 556 126 Q 560 130, 564 126" fill="none" stroke="#f59e0b" stroke-width="1.7" />
        <path d="M 550.5 120.5 Q 555 122, 556 126 Q 557 130, 561.5 131.5" fill="none" stroke="#ff554d" stroke-width="1.4" />
        <circle cx="556" cy="126" r="2.8" fill="#f8fafc" stroke="#f59e0b" stroke-width="1" />
      </g>
      <text x="572" y="106" text-anchor="middle" fill="#fbbf24" font-size="9.5" font-weight="700" font-family="Oxanium, Consolas, monospace">TURBO</text>
    </g>

    <!-- CAJA DE CAMBIOS -->
    <rect x="552" y="157" width="86" height="36" rx="6" fill="#121826" stroke="#94a3b8" stroke-width="1.8" />
    <text x="595" y="147" text-anchor="middle" fill="#94a3b8" font-size="9.5" font-weight="700" font-family="Oxanium, Consolas, monospace">{t['pu_gearbox']}</text>
    <line x1="554" y1="171" x2="650" y2="171" stroke="#e10600" stroke-width="3" class="flow-ice" />
    <line x1="554" y1="181" x2="650" y2="181" stroke-width="3" class="flow-elec" />

    <!-- MGU-K -->
    <rect x="444" y="241" width="90" height="38" rx="8" fill="#0d1522" class="mguk-stroke" stroke-width="2" />
    <g class="pu-spin-fast">
      <circle cx="466" cy="260" r="11" fill="none" class="mguk-stroke" stroke-width="2.2" stroke-dasharray="6 4" />
      <line x1="466" y1="251" x2="466" y2="269" class="mguk-stroke" stroke-width="1.8" />
      <line x1="457" y1="260" x2="475" y2="260" class="mguk-stroke" stroke-width="1.8" />
      <circle cx="466" cy="260" r="3" class="mguk-fill" />
    </g>
    <text x="506" y="264" text-anchor="middle" class="mguk-fill" font-size="12" font-weight="700" font-family="Oxanium, Consolas, monospace">MGU-K</text>
    <text id="mgukLbl" x="489" y="295" text-anchor="middle" class="mguk-fill" font-size="11.5" font-weight="700" font-family="Oxanium, Consolas, monospace">0 kW</text>
    <path d="M 534 260 L 574 260 L 574 183" fill="none" stroke-width="3.4" class="flow-elec" filter="url(#glowGreen)" />

    <!-- DIFERENCIAL TRASERO -->
    <circle cx="658" cy="175" r="11" fill="#161e2e" stroke="#f1f5f9" stroke-width="2.2" />
    <circle cx="658" cy="175" r="4" class="mguk-fill" />
      </svg>
    </div>

    <div id="mapPanel" class="map-panel" style="display:none;">
      <div class="map-head">
        <span>{t['pu_map_head']}</span>
        <div class="map-legend">
          <span><span class="dot" style="background:#00e676;"></span>{t['pu_leg_dep']}</span>
          <span><span class="dot" style="background:#38bdf8;"></span>{t['pu_leg_brk']}</span>
          <span><span class="dot" style="background:#f59e0b;"></span>{t['pu_leg_clip']}</span>
          <span><span class="dot" style="background:#64748b;"></span>{t['pu_leg_ice']}</span>
        </div>
      </div>
      <svg id="trackSvg" viewBox="0 0 520 400" style="width:100%; height:auto; max-height:330px; display:block; margin:auto;" xmlns="http://www.w3.org/2000/svg"></svg>
    </div>
  </div>

  <div id="lapStrip" class="lap-strip" title="{t['pu_strip_title']}"></div>

  <div class="controls">
    <button id="playBtn" class="btn">{t['pu_pause']}</button>
    <input id="scrubber" type="range" min="0" max="1" value="0" />
  </div>
</div>

<script>
  const DATA = {payload};
  const TXT = {i18n_js};
  const N = DATA.dist.length;
  const svg = document.getElementById("puSvg");
  const pill = document.getElementById("modePill");
  const esBar = document.getElementById("esFillBar");
  const mgukLbl = document.getElementById("mgukLbl");
  const valDist = document.getElementById("valDist");
  const valSpeed = document.getElementById("valSpeed");
  const valKw = document.getElementById("valKw");
  const valSoc = document.getElementById("valSoc");
  const scrubber = document.getElementById("scrubber");
  const playBtn = document.getElementById("playBtn");
  const lapStrip = document.getElementById("lapStrip");
  const mapPanel = document.getElementById("mapPanel");
  const trackSvg = document.getElementById("trackSvg");

  function modeColor(p, brk) {{
    if (brk && p < -5) return "#38bdf8";
    if (p < -5) return "#f59e0b";
    if (p > 10) return "#00e676";
    return "#64748b";
  }}

  // Construir barra de perfil energético de toda la vuelta
  const segEls = [];
  for (let k = 0; k < N; k++) {{
    const el = document.createElement("div");
    el.className = "lap-seg";
    el.style.background = modeColor(DATA.p_kw[k], DATA.brk[k]);
    el.addEventListener("click", () => render(k));
    lapStrip.appendChild(el);
    segEls.push(el);
  }}

  // Construir mapa 2D real del circuito si hay coordenadas
  let carDot = null;
  let carHalo = null;
  const sectorPts = [];
  if (DATA.tx && DATA.tx.length >= 10) {{
    mapPanel.style.display = "flex";
    const M = DATA.tx.length;
    const xMin = Math.min(...DATA.tx), xMax = Math.max(...DATA.tx);
    const yMin = Math.min(...DATA.ty), yMax = Math.max(...DATA.ty);
    const dx = Math.max(xMax - xMin, 0.01);
    const dy = Math.max(yMax - yMin, 0.01);
    const padX = 34, padY = 24;
    const W = 520 - 2 * padX, H = 400 - 2 * padY;
    const scale = Math.min(W / dx, H / dy);
    const offX = padX + (W - dx * scale) / 2;
    const offY = padY + (H - dy * scale) / 2;

    const mapPt = (x, y) => [offX + (x - xMin) * scale, offY + (yMax - y) * scale];

    // Interpolar una posición (px, py) para cada uno de los N micro-sectores
    for (let k = 0; k < N; k++) {{
      const u = (k / N) * (M - 1);
      const i0 = Math.floor(u);
      const i1 = Math.min(M - 1, i0 + 1);
      const t = u - i0;
      const x = DATA.tx[i0] + (DATA.tx[i1] - DATA.tx[i0]) * t;
      const y = DATA.ty[i0] + (DATA.ty[i1] - DATA.ty[i0]) * t;
      sectorPts.push(mapPt(x, y));
    }}

    const ns = "http://www.w3.org/2000/svg";
    // Base asfalto
    const basePts = DATA.tx.map((x, j) => mapPt(x, DATA.ty[j]).map(v => v.toFixed(1)).join(",")).join(" ");
    const basePoly = document.createElementNS(ns, "polyline");
    basePoly.setAttribute("points", basePts);
    basePoly.setAttribute("fill", "none");
    basePoly.setAttribute("stroke", "#1e293b");
    basePoly.setAttribute("stroke-width", "14");
    basePoly.setAttribute("stroke-linecap", "round");
    basePoly.setAttribute("stroke-linejoin", "round");
    trackSvg.appendChild(basePoly);

    // Segmentos coloreados por modo energético (clicables)
    for (let k = 0; k < N; k++) {{
      const [x1, y1] = sectorPts[k];
      const [x2, y2] = sectorPts[(k + 1) % N];
      const seg = document.createElementNS(ns, "line");
      seg.setAttribute("x1", x1.toFixed(1));
      seg.setAttribute("y1", y1.toFixed(1));
      seg.setAttribute("x2", x2.toFixed(1));
      seg.setAttribute("y2", y2.toFixed(1));
      seg.setAttribute("stroke", modeColor(DATA.p_kw[k], DATA.brk[k]));
      seg.setAttribute("stroke-width", "5.5");
      seg.setAttribute("stroke-linecap", "round");
      seg.style.cursor = "pointer";
      seg.addEventListener("click", () => render(k));
      trackSvg.appendChild(seg);
    }}

    // Marca de salida/meta en sector 0
    const [sx, sy] = sectorPts[0];
    const sf = document.createElementNS(ns, "circle");
    sf.setAttribute("cx", sx.toFixed(1));
    sf.setAttribute("cy", sy.toFixed(1));
    sf.setAttribute("r", "6.5");
    sf.setAttribute("fill", "#ffffff");
    sf.setAttribute("stroke", "#0b0f17");
    sf.setAttribute("stroke-width", "2");
    trackSvg.appendChild(sf);

    const sfLbl = document.createElementNS(ns, "text");
    sfLbl.setAttribute("x", (sx + 11).toFixed(1));
    sfLbl.setAttribute("y", (sy + 4).toFixed(1));
    sfLbl.setAttribute("fill", "#e2e8f0");
    sfLbl.setAttribute("font-size", "11");
    sfLbl.setAttribute("font-weight", "700");
    sfLbl.setAttribute("font-family", "Oxanium, Consolas, monospace");
    sfLbl.textContent = TXT.finish;
    trackSvg.appendChild(sfLbl);

    // Halo y punto del coche en vivo
    carHalo = document.createElementNS(ns, "circle");
    carHalo.setAttribute("class", "car-halo");
    carHalo.setAttribute("cx", sx.toFixed(1));
    carHalo.setAttribute("cy", sy.toFixed(1));
    carHalo.setAttribute("r", "10");
    carHalo.setAttribute("fill", "#e10600");
    trackSvg.appendChild(carHalo);

    carDot = document.createElementNS(ns, "circle");
    carDot.setAttribute("cx", sx.toFixed(1));
    carDot.setAttribute("cy", sy.toFixed(1));
    carDot.setAttribute("r", "7");
    carDot.setAttribute("fill", "#e10600");
    carDot.setAttribute("stroke", "#ffffff");
    carDot.setAttribute("stroke-width", "2");
    trackSvg.appendChild(carDot);
  }}

  scrubber.max = Math.max(0, N - 1);
  let idx = 0;
  let playing = true;
  let speedFactor = 2.0;  // 2x por defecto (~40-50 s por vuelta); 1x = tiempo real físico
  let timer = null;

  function render(i) {{
    if (segEls[idx]) segEls[idx].classList.remove("active");
    idx = i;
    if (segEls[idx]) segEls[idx].classList.add("active");
    scrubber.value = i;

    if (carDot && sectorPts[i]) {{
      const [cx, cy] = sectorPts[i];
      carDot.setAttribute("cx", cx.toFixed(1));
      carDot.setAttribute("cy", cy.toFixed(1));
      carHalo.setAttribute("cx", cx.toFixed(1));
      carHalo.setAttribute("cy", cy.toFixed(1));
    }}

    const d = DATA.dist[i];
    const v = DATA.speed[i];
    const p = DATA.p_kw[i];
    const s = DATA.soc[i];
    const brk = DATA.brk[i];

    valDist.textContent = d.toFixed(0) + " m";
    valSpeed.textContent = v.toFixed(1) + " km/h";
    valKw.textContent = (p >= 0 ? "+" : "") + p.toFixed(0) + " kW";
    valSoc.textContent = s.toFixed(2) + " MJ";
    mgukLbl.textContent = (p >= 0 ? "+" : "") + p.toFixed(0) + " kW";

    const ratio = Math.max(0.03, Math.min(1.0, s / DATA.soc_max));
    esBar.setAttribute("width", (56 * ratio).toFixed(1));
    esBar.setAttribute("fill", ratio > 0.4 ? "#38bdf8" : (ratio > 0.2 ? "#f59e0b" : "#e10600"));

    svg.classList.remove("ice-only", "clipping", "braking");
    pill.classList.remove("ice-only", "clipping", "braking");

    if (brk && p < -5) {{
      svg.classList.add("braking");
      pill.classList.add("braking");
      pill.textContent = TXT.mode_brk + p.toFixed(0) + " kW";
      valKw.style.color = "#38bdf8";
    }} else if (p < -5) {{
      svg.classList.add("clipping");
      pill.classList.add("clipping");
      pill.textContent = TXT.mode_clip + p.toFixed(0) + " kW";
      valKw.style.color = "#f59e0b";
    }} else if (p > 10) {{
      pill.textContent = TXT.mode_dep + p.toFixed(0) + " kW)";
      valKw.style.color = "#00e676";
    }} else {{
      svg.classList.add("ice-only");
      pill.classList.add("ice-only");
      pill.textContent = TXT.mode_ice;
      valKw.style.color = "#94a3b8";
    }}
  }}

  function scheduleNext() {{
    if (timer) clearTimeout(timer);
    if (!playing) return;
    // Duración física real de un micro-sector de 50 m según la velocidad actual del monoplaza
    const v_ms = Math.max(DATA.speed[idx] / 3.6, 12.0);
    const realMs = (50.0 / v_ms) * 1000.0;
    const waitMs = Math.max(90, realMs / speedFactor);
    timer = setTimeout(() => {{
      if (playing) {{
        render((idx + 1) % N);
        scheduleNext();
      }}
    }}, waitMs);
  }}

  playBtn.addEventListener("click", () => {{
    playing = !playing;
    playBtn.textContent = playing ? TXT.pause : TXT.play;
    if (playing) scheduleNext();
    else if (timer) clearTimeout(timer);
  }});

  scrubber.addEventListener("input", (e) => {{
    render(parseInt(e.target.value, 10));
  }});

  document.querySelectorAll(".btn-sec").forEach((b) => {{
    b.addEventListener("click", () => {{
      document.querySelectorAll(".btn-sec").forEach((x) => x.classList.remove("active"));
      b.classList.add("active");
      speedFactor = parseFloat(b.dataset.speed);
      if (playing) scheduleNext();
    }});
  }});

  render(0);
  scheduleNext();
</script>
</body>
</html>
"""
