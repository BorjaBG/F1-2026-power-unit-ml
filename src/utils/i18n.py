"""Diccionario bilingüe (ES/EN) para el simulador web F1 2026 Power Unit ML."""

TRANSLATIONS: dict[str, dict[str, str]] = {
    "es": {
        # Cabecera global y unidades
        "unit_lap": "v",
        "topbar_title": "POWER UNIT ML — SIMULADOR PIT-WALL",
        "topbar_tag": "PIML + RL · 23 GPs",
        # Sidebar
        "sb_header": "Configuración de carrera",
        "sb_gp_label": "Gran Premio (Calendario 2026)",
        "sb_cat": "Categoría",
        "sb_split": "Split RL",
        "sb_harvest": "Recarga FIA",
        "sb_fuel": "Combustible",
        "sb_laps_label": "Número de vueltas",
        "sb_laps_help": "Por defecto: distancia oficial FIA del {gp_name} ({official_laps} vueltas).",
        "sb_soc_label": "Batería inicial — SoC (MJ)",
        "sb_trail_label": "Frenada regenerativa proporcional (trail braking)",
        "sb_whatif_title": "Escenario What-if reglamentario (FIA)",
        "sb_whatif_caption": "Modifica los límites FIA del circuito para ver cómo reacciona el agente sin re-entrenar.",
        "sb_harvest_slider": "Límite recarga por vuelta (MJ)",
        "sb_mguk_slider": "Potencia máxima MGU-K (kW)",
        "sb_ice_slider": "Potencia máxima ICE (kW)",
        "sb_ice_help": "Referencia FIA 2026: 400 kW (~536 CV). Permite simular desde modo ahorro (300 kW) hasta ICE de alta potencia (500 kW).",
        "sb_about_btn": "Sobre el proyecto",
        "sb_pres_btn": "Ver presentación (GitHub Pages)",
        # Categorías y sesiones
        "cat_Alta": "Alta",
        "cat_Media": "Media",
        "cat_Baja": "Baja",
        "session_R": "Carrera (R)",
        "session_Q": "Clasificación (Q)",
        # Cabecera del circuito
        "hud_laps": "vueltas",
        "hud_cat": "Categoría",
        "hud_split": "Split",
        "hud_base": "Base",
        # KPIs principales
        "kpi_pace_lbl": "Ritmo medio (IA)",
        "kpi_pace_tip": "Tiempo medio por vuelta optimizado por el agente SAC continuo (gestión adaptativa de batería y MGU-K) frente a la política conservadora Eco.",
        "kpi_pace_sub": "{delta:+.3f} s/v vs Eco",
        "kpi_gain_lbl": "Ventaja en carrera",
        "kpi_gain_tip": "Tiempo total ganado (o perdido) al final de la carrera por el mapa motor de la IA frente a rodar en modo Eco constante.",
        "kpi_gain_sub": "En {n_laps} vueltas frente a Eco",
        "kpi_dep_lbl": "Batería agotada (0 MJ)",
        "kpi_dep_tip": "Porcentaje de la carrera en el que la batería cae a 0 MJ, provocando la pérdida brusca de hasta 350 kW eléctricos. 0 % indica gestión limpia sin colapsos.",
        "kpi_dep_sub": "Política Ataque: {pct:.1f} % sin batería",
        "kpi_real_lbl": "Desviación vs. F1 real",
        "kpi_real_tip": "Diferencia porcentual entre el ritmo simulado y la mediana real de vueltas limpias FIA 2026 en este circuito. Al cambiar sliders What-if refleja cuánto te alejas del reglamento real.",
        "kpi_real_sub": "Mediana real 2026: {med}",
        "kpi_real_na": "Sin vueltas limpias reales",
        "nd": "N/D",
        # Pestañas
        "tab_lap": "Telemetría de vuelta",
        "tab_pu": "Power Unit en vivo",
        "tab_race": "Evolución de carrera",
        "tab_real": "Validación vs. F1 Real",
        # Captions de pestañas
        "cap_lap": "Haz clic y arrastra sobre cualquier tramo para hacer zoom sincronizado en los 3 paneles (doble clic para restablecer).",
        "cap_pu": "Reproducción animada de la Unidad de Potencia 2026 conectada a la última vuelta simulada de {gp_name}: observa los cambios entre Despliegue, Super-Clipping, Solo ICE y Frenada Regenerativa.",
        "cap_race": "Compara cómo gestiona la batería el agente SAC frente a Eco y Ataque a lo largo de la carrera (observa el colapso de Ataque al agotar el SoC y la mejora progresiva al quemar combustible).",
        "cap_real": "Validación física directa comparando la vuelta simulada por el agente SAC frente a los datos reales de telemetría y tiempos de carrera F1 2026 de {gp_name}.",
        # Gráfica 1: Telemetría de vuelta
        "g1_title": "Telemetría de última vuelta — {gp_name}",
        "g1_sub1": "Velocidad (km/h) — SAC Generalista vs. Eco",
        "g1_sub2": "Potencia MGU-K (kW) — Despliegue (+) vs. Regeneración (-)",
        "g1_sub3": "Estado de carga de batería — SoC (MJ)",
        "g1_tr_sac": "Velocidad SAC",
        "g1_tr_eco": "Velocidad Eco",
        "g1_tr_dep": "Despliegue (+kW)",
        "g1_tr_harv": "Regeneración (-kW)",
        "g1_tr_soc": "SoC batería (MJ)",
        "g1_hv_dep": "Despliegue",
        "g1_hv_harv": "Recarga",
        "g1_xaxis": "Distancia en la vuelta (m)",
        # Gráfica 2: Evolución de carrera + Tabla
        "g2_title": "Evolución de carrera ({n_laps} vueltas) — {gp_name}",
        "g2_sub1": "Estado de batería al cruzar meta — SoC (MJ)",
        "g2_sub2": "Ritmo de carrera — Tiempo por vuelta (s) con consumo de combustible",
        "g2_tr_sac": "SAC (IA)",
        "g2_tr_eco": "Eco",
        "g2_tr_atk": "Ataque",
        "g2_soc_target": "Objetivo SoC ({target:.1f} MJ)",
        "g2_yaxis_time": "Tiempo (s)",
        "g2_xaxis": "Número de vuelta",
        "tbl_heading": "#### Comparativa de estrategias — {gp_name} ({n_laps} vueltas)",
        "tbl_col_strat": "Estrategia",
        "tbl_col_pace": "Ritmo medio",
        "tbl_col_delta": "Delta vs Eco (s/v)",
        "tbl_col_gain": "Ventaja carrera",
        "tbl_col_dep": "Batería agotada (%)",
        "tbl_col_soc_mean": "SoC medio (MJ)",
        "tbl_col_soc_end": "SoC V{n_laps} (MJ)",
        "tbl_col_smooth": "Suavidad |Δp| (kW)",
        "tbl_row_sac": "SAC Generalista (IA)",
        "tbl_row_eco": "Eco constante (máx. recarga)",
        "tbl_row_atk": "Ataque constante (máx. despliegue)",
        # Gráfica 3 & 4: Validación real
        "val_med_lbl": "Mediana real F1 2026",
        "val_med_tip": "Tiempo mediano de vuelta limpia registrado por la parrilla real en la temporada F1 2026 en este circuito (excluyendo pit-stops y Safety Car).",
        "val_med_sub": "SAC: {err:+.2f} % vs mediana",
        "val_p10_lbl": "Ritmo real p10 (cabeza)",
        "val_p10_tip": "Percentil 10 de las vueltas limpias reales: representa el ritmo de los monoplazas de cabeza rodando con pista despejada.",
        "val_p10_sub": "SAC: {err:+.2f} % vs ritmo cabeza",
        "val_corr_lbl": "Correlación velocidad (r)",
        "val_corr_tip": "Correlación de Pearson entre el perfil de velocidad simulado y la mediana real micro-sector a micro-sector (1.0000 indica ajuste perfecto de forma).",
        "val_corr_sub": "Perfil de vuelta completa",
        "val_mae_lbl": "Error medio velocidad (MAE)",
        "val_mae_tip": "Diferencia absoluta media en km/h entre la velocidad simulada por el agente SAC y la telemetría real agregada en bloques de 50 m.",
        "val_mae_sub": "Base {session}",
        "val_no_data": "Sin datos reales suficientes",
        "g3_title": "Perfil de velocidad: Simulador SAC vs. F1 2026 Real — {gp_name}",
        "g3_tr_real": "F1 2026 Real (mediana)",
        "g3_tr_sim": "Simulador SAC",
        "g3_xaxis": "Distancia en la vuelta (m)",
        "g3_yaxis": "Velocidad (km/h)",
        "g4_title": "Distribución de tiempos de vuelta reales ({n} vueltas limpias) — {gp_name}",
        "g4_hover": "Tiempo ~%{x:.2f} s | %{y} vueltas<extra></extra>",
        "g4_med_ann": "Mediana real ({t})",
        "g4_xaxis": "Tiempo de vuelta (s)",
        "g4_yaxis": "Frecuencia",
        "g4_no_hist": "No hay suficientes vueltas limpias en el archivo para dibujar el histograma de tiempos reales.",
        "val_exp_title": "Metodología y criterios de validación física",
        "val_exp_md": """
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
               el entorno cambia automáticamente a la sesión de clasificación (`Q`), indicándolo en la cabecera del circuito.
        """,
        # Modal Sobre el proyecto
        "about_title": "Sobre el proyecto — F1 2026 Power Unit ML",
        "about_col_a": """
            **1. Gemelo Digital PIML (LightGBM 100 % causal)**
            - Modela el tiempo por micro-sector de `50 m` usando física cinemática (`t_kin_prev`) + residuos aprendidos.
            - Entrenado en **7 circuitos secos** (`TRAIN_ROUNDS`) y validado *Zero-Shot* en circuitos jamás vistos.
            - Sin fuga de datos: no usa variables futuras ni etiquetas de clustering.

            **2. Control Continuo MGU-K (SAC Multi-Circuito)**
            - Espacio de acción continuo `Box([-1, 1])` con **frenada regenerativa proporcional (*trail braking*)**.
            - **15 observaciones agnósticas al trazado**: estado físico + *lookahead* (`+150 m`, `+400 m`, distancia a la próxima frenada) + contexto reglamentario FIA (`MJ/vuelta` y `kW`).
            - Entrenado **exclusivamente en los mismos 7 circuitos** (`100.000` pasos) → generaliza *Zero-Shot* a los otros **16 Grandes Premios**.
        """,
        "about_col_b": """
            **Resultados clave validados (vueltas oficiales FIA)**
            - **4 circuitos Zero-Shot oficiales** (`Mónaco`, `Silverstone`, `Bakú`, `Qatar`):
              **`0` pasos agotados** y **`-0.059 s/v`** en media frente a agentes especialistas entrenados circuito a circuito.
            - **Calendario completo (`23/23` GPs):** ganancia media de **`~3.5 s/v`** frente a política `Eco` y desvío medio absoluto del **`2.27 %`** vs. mediana real F1 2026.
            - **Robustez *What-if*:** responde de forma físicamente coherente al modificar límites FIA (`MJ/v`, `MGU-K kW`), potencia del `ICE` (`300–500 kW`), `SoC` inicial o frenada sin re-entrenar.

            **Enlaces del proyecto**
            - [Presentación interactiva en GitHub Pages](https://borjabg.github.io/F1-2026-power-unit-ml/)
            - [Código fuente y documentación en GitHub](https://github.com/BorjaBG/F1-2026-power-unit-ml)
        """,
        # Widget Power Unit (pu_widget.py)
        "pu_dist": "Distancia",
        "pu_speed": "Velocidad",
        "pu_mguk": "Potencia MGU-K",
        "pu_soc": "Batería SoC",
        "pu_gearbox": "CAJA DE CAMBIOS",
        "pu_finish": "META",
        "pu_pause": "⏸ Pausa",
        "pu_play": "▶ Play",
        "pu_1x": "1x (Real)",
        "pu_map_head": "MAPA EN VIVO · CLIC PARA SALTAR",
        "pu_leg_dep": "Despliegue",
        "pu_leg_brk": "Frenada",
        "pu_leg_clip": "Super-Clipping",
        "pu_leg_ice": "Solo ICE",
        "pu_strip_title": "Perfil energético de la vuelta (Verde: Despliegue, Azul: Frenada, Ámbar: Super-Clipping, Gris: Solo ICE)",
        "pu_mode_brk": "● FRENADA REGENERATIVA · ",
        "pu_mode_clip": "● SUPER-CLIPPING EN RECTA · ",
        "pu_mode_dep": "● DESPLIEGUE ELÉCTRICO · ICE + MGU-K (+",
        "pu_mode_ice": "● SOLO ICE / CRUCERO · 0 kW",
    },
    "en": {
        # Global header & units
        "unit_lap": "lap",
        "topbar_title": "POWER UNIT ML — PIT-WALL SIMULATOR",
        "topbar_tag": "PIML + RL · 23 GPs",
        # Sidebar
        "sb_header": "Race Configuration",
        "sb_gp_label": "Grand Prix (2026 Calendar)",
        "sb_cat": "Category",
        "sb_split": "RL Split",
        "sb_harvest": "FIA Harvest",
        "sb_fuel": "Fuel Burn",
        "sb_laps_label": "Number of laps",
        "sb_laps_help": "Default: official FIA race distance for {gp_name} ({official_laps} laps).",
        "sb_soc_label": "Initial battery — SoC (MJ)",
        "sb_trail_label": "Proportional regen braking (trail braking)",
        "sb_whatif_title": "FIA Regulatory What-if Scenario",
        "sb_whatif_caption": "Modify FIA circuit limits to test how the agent adapts without retraining.",
        "sb_harvest_slider": "Harvest limit per lap (MJ)",
        "sb_mguk_slider": "Max MGU-K power (kW)",
        "sb_ice_slider": "Max ICE power (kW)",
        "sb_ice_help": "FIA 2026 baseline: 400 kW (~536 hp). Simulate from saving mode (300 kW) up to high-output ICE (500 kW).",
        "sb_about_btn": "About the project",
        "sb_pres_btn": "View presentation (GitHub Pages)",
        # Categories & sessions
        "cat_Alta": "High",
        "cat_Media": "Medium",
        "cat_Baja": "Low",
        "session_R": "Race (R)",
        "session_Q": "Qualifying (Q)",
        # Circuit header
        "hud_laps": "laps",
        "hud_cat": "Category",
        "hud_split": "Split",
        "hud_base": "Base",
        # Main KPIs
        "kpi_pace_lbl": "Avg Pace (AI)",
        "kpi_pace_tip": "Average lap time optimized by the continuous SAC agent (adaptive battery and MGU-K control) compared to the conservative Eco baseline.",
        "kpi_pace_sub": "{delta:+.3f} s/lap vs Eco",
        "kpi_gain_lbl": "Race Gain",
        "kpi_gain_tip": "Total race time gained (or lost) by the AI engine map over full race distance compared to running constant Eco mode.",
        "kpi_gain_sub": "Over {n_laps} laps vs Eco",
        "kpi_dep_lbl": "Battery Depleted (0 MJ)",
        "kpi_dep_tip": "Percentage of the race where battery charge drops to 0 MJ, causing an abrupt loss of up to 350 kW electric power. 0 % means clean energy management.",
        "kpi_dep_sub": "Attack policy: {pct:.1f} % depleted",
        "kpi_real_lbl": "Deviation vs. Real F1",
        "kpi_real_tip": "Percentage gap between simulated pace and the real FIA 2026 clean-lap median at this circuit. When changing What-if sliders, shows how far you move from the real baseline.",
        "kpi_real_sub": "Real 2026 median: {med}",
        "kpi_real_na": "No clean real laps available",
        "nd": "N/A",
        # Tabs
        "tab_lap": "Lap Telemetry",
        "tab_pu": "Live Power Unit",
        "tab_race": "Race Evolution",
        "tab_real": "Real F1 Validation",
        # Tab captions
        "cap_lap": "Click and drag across any section for synchronized zoom on all 3 panels (double-click to reset).",
        "cap_pu": "Live animated 2026 Power Unit synchronized with the final simulated lap of {gp_name}: watch transitions between Deployment, Super-Clipping, ICE-Only, and Regenerative Braking.",
        "cap_race": "Compare how the SAC agent manages battery charge against Eco and Attack over the race (notice Attack collapsing at 0 MJ and pace improving as fuel burns off).",
        "cap_real": "Direct physical validation comparing the SAC simulated lap against real 2026 F1 telemetry and race lap times at {gp_name}.",
        # Chart 1: Lap Telemetry
        "g1_title": "Final Lap Telemetry — {gp_name}",
        "g1_sub1": "Speed (km/h) — Generalist SAC vs. Eco",
        "g1_sub2": "MGU-K Power (kW) — Deployment (+) vs. Harvesting (-)",
        "g1_sub3": "Battery State of Charge — SoC (MJ)",
        "g1_tr_sac": "SAC Speed",
        "g1_tr_eco": "Eco Speed",
        "g1_tr_dep": "Deployment (+kW)",
        "g1_tr_harv": "Harvesting (-kW)",
        "g1_tr_soc": "Battery SoC (MJ)",
        "g1_hv_dep": "Deploy",
        "g1_hv_harv": "Harvest",
        "g1_xaxis": "Lap distance (m)",
        # Chart 2: Race Evolution + Table
        "g2_title": "Race Evolution ({n_laps} laps) — {gp_name}",
        "g2_sub1": "Battery State of Charge at Start/Finish — SoC (MJ)",
        "g2_sub2": "Race Pace — Lap Time (s) with Fuel Burn Effect",
        "g2_tr_sac": "SAC (AI)",
        "g2_tr_eco": "Eco",
        "g2_tr_atk": "Attack",
        "g2_soc_target": "Target SoC ({target:.1f} MJ)",
        "g2_yaxis_time": "Lap Time (s)",
        "g2_xaxis": "Lap number",
        "tbl_heading": "#### Strategy Comparison — {gp_name} ({n_laps} laps)",
        "tbl_col_strat": "Strategy",
        "tbl_col_pace": "Avg Pace",
        "tbl_col_delta": "Delta vs Eco (s/lap)",
        "tbl_col_gain": "Race Gain",
        "tbl_col_dep": "Depleted (%)",
        "tbl_col_soc_mean": "Avg SoC (MJ)",
        "tbl_col_soc_end": "SoC L{n_laps} (MJ)",
        "tbl_col_smooth": "Smoothness |Δp| (kW)",
        "tbl_row_sac": "Generalist SAC (AI)",
        "tbl_row_eco": "Constant Eco (max harvest)",
        "tbl_row_atk": "Constant Attack (max deploy)",
        # Chart 3 & 4: Real Validation
        "val_med_lbl": "Real F1 2026 Median",
        "val_med_tip": "Median clean lap time recorded by the real F1 2026 grid at this circuit (excluding pit-stops and Safety Car laps).",
        "val_med_sub": "SAC: {err:+.2f} % vs median",
        "val_p10_lbl": "Real p10 Pace (Front)",
        "val_p10_tip": "10th percentile of clean real laps: represents the front-running pace in clean air.",
        "val_p10_sub": "SAC: {err:+.2f} % vs front pace",
        "val_corr_lbl": "Speed Correlation (r)",
        "val_corr_tip": "Pearson correlation between simulated speed trace and real 50 m median telemetry across the lap (1.0000 = perfect shape match).",
        "val_corr_sub": "Full lap speed profile",
        "val_mae_lbl": "Speed Mean Error (MAE)",
        "val_mae_tip": "Mean absolute difference in km/h between the SAC simulated speed and real telemetry aggregated in 50 m micro-sectors.",
        "val_mae_sub": "Base {session}",
        "val_no_data": "Insufficient real data",
        "g3_title": "Speed Profile: SAC Simulator vs. Real F1 2026 — {gp_name}",
        "g3_tr_real": "Real F1 2026 (median)",
        "g3_tr_sim": "SAC Simulator",
        "g3_xaxis": "Lap distance (m)",
        "g3_yaxis": "Speed (km/h)",
        "g4_title": "Real Lap Time Distribution ({n} clean laps) — {gp_name}",
        "g4_hover": "Lap time ~%{x:.2f} s | %{y} laps<extra></extra>",
        "g4_med_ann": "Real median ({t})",
        "g4_xaxis": "Lap time (s)",
        "g4_yaxis": "Frequency",
        "g4_no_hist": "Not enough clean laps in the dataset to plot the real lap time histogram.",
        "val_exp_title": "Physical validation methodology and criteria",
        "val_exp_md": """
            This tab benchmarks the **Generalist SAC** simulation against real **2026 F1** telemetry and race records.
            Four modeling aspects are key to interpreting each metric:

            1. **Unanchored primary validation (lap times & histogram):**
               Simulated average lap time (`s/lap`) is integrated step by step from the **PIML Digital Twin**
               (100 % causal LightGBM), the kinematic delta from **MGU-K** power (`delta_a`), and fuel mass burn
               (`100 kg → 0 kg`). The simulator **never receives real `LapTime_s` as input**. The histogram shows clean
               race laps only (excluding pit-stops and Safety Car) and compares AI pace against both the **real median**
               (midfield race traffic) and **p10** (front-running clean air).

            2. **Micro-sector resolution (`50 m`) and reference smoothing:**
               The *"Real F1 2026 (median)"* speed curve aggregates the entire grid into `50 m` spatial bins (~90–120
               steps per lap), making it naturally smoother than a single raw qualifying trace.

            3. **Full-race numerical stability (`70/30` speed anchoring):**
               Without proprietary per-team tyre, aero downforce, and lateral grip models, running open-loop speed over
               ~5,000 consecutive steps would drift. Updating state speed as `0.7 × median_track_speed + 0.3 ×
               PIML_MGUK_speed` keeps closed-loop stability; thus **speed correlation `r` and `MAE`** verify loop
               coherence, while **lap time vs. real distribution** is the primary physical test.

            4. **Automatic telemetry quality fallback (`R → Q`):**
               Race (`R`) telemetry is used by default. If a round has degraded or incomplete race telemetry (`< 500`
               rows, missing deceleration, or `> 50 %` braking sectors, as in R11 Hungary), the environment
               automatically falls back to Qualifying (`Q`), shown in the circuit header.
        """,
        # About modal
        "about_title": "About the Project — F1 2026 Power Unit ML",
        "about_col_a": """
            **1. PIML Digital Twin (100 % Causal LightGBM)**
            - Models `50 m` micro-sector time via kinematic physics (`t_kin_prev`) + learned residuals.
            - Trained on **7 dry circuits** (`TRAIN_ROUNDS`) and validated *Zero-Shot* on unseen tracks.
            - Zero data leakage: no future variables or clustering labels used as features.

            **2. Continuous MGU-K Control (Multi-Circuit SAC)**
            - Continuous action space `Box([-1, 1])` with **proportional regenerative braking (*trail braking*)**.
            - **15 track-agnostic observations**: physical state + *lookahead* (`+150 m`, `+400 m`, distance to next braking zone) + FIA regulatory context (`MJ/lap` and `kW`).
            - Trained **exclusively on the same 7 circuits** (`100,000` steps) → generalizes *Zero-Shot* to the remaining **16 Grands Prix**.
        """,
        "about_col_b": """
            **Validated Key Results (Official FIA Race Laps)**
            - **4 official Zero-Shot circuits** (`Monaco`, `Silverstone`, `Baku`, `Qatar`):
              **`0` depleted steps** and **`-0.059 s/lap`** faster on average than per-circuit specialist agents.
            - **Full 2026 calendar (`23/23` GPs):** **`~3.5 s/lap`** average gain vs. `Eco` baseline and **`2.27 %`** mean absolute deviation vs. real F1 2026 medians.
            - ***What-if* robustness:** responds physically coherently when varying FIA limits (`MJ/lap`, `MGU-K kW`), `ICE` power (`300–500 kW`), initial `SoC`, or braking without retraining.

            **Project Links**
            - [Interactive Presentation on GitHub Pages](https://borjabg.github.io/F1-2026-power-unit-ml/)
            - [Source Code & Documentation on GitHub](https://github.com/BorjaBG/F1-2026-power-unit-ml)
        """,
        # Power Unit Widget (pu_widget.py)
        "pu_dist": "Distance",
        "pu_speed": "Speed",
        "pu_mguk": "MGU-K Power",
        "pu_soc": "Battery SoC",
        "pu_gearbox": "GEARBOX",
        "pu_finish": "FINISH",
        "pu_pause": "⏸ Pause",
        "pu_play": "▶ Play",
        "pu_1x": "1x (Real)",
        "pu_map_head": "LIVE TRACK MAP · CLICK TO JUMP",
        "pu_leg_dep": "Deploy",
        "pu_leg_brk": "Braking",
        "pu_leg_clip": "Super-Clipping",
        "pu_leg_ice": "ICE Only",
        "pu_strip_title": "Lap energy profile (Green: Deploy, Blue: Braking, Amber: Super-Clipping, Grey: ICE Only)",
        "pu_mode_brk": "● REGENERATIVE BRAKING · ",
        "pu_mode_clip": "● STRAIGHT-LINE SUPER-CLIPPING · ",
        "pu_mode_dep": "● ELECTRIC DEPLOYMENT · ICE + MGU-K (+",
        "pu_mode_ice": "● ICE ONLY / CRUISE · 0 kW",
    },
}


def get_texts(lang: str = "es") -> dict[str, str]:
    """Devuelve el diccionario de textos localizados para el idioma solicitado.

    Args:
        lang (str, optional): Código de idioma (``"es"`` o ``"en"``). Cualquier
            valor distinto de ``"en"`` devuelve español por defecto.

    Returns:
        dict[str, str]: Mapa clave-texto para la interfaz Streamlit y el widget SVG.
    """
    return TRANSLATIONS["en"] if str(lang).lower().startswith("en") else TRANSLATIONS["es"]
