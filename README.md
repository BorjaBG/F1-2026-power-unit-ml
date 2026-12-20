# F1 2026 Power Unit ML — Optimización de Mapas Motor (*Circuit-Agnostic*)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-PIML_Causal-2ECC71)
![RL](https://img.shields.io/badge/RL-SAC_%2F_PPO_Stable--Baselines3-FF6F00)
![FastF1](https://img.shields.io/badge/Data-FastF1_2026_Telemetry-E10600)
[![Presentación](https://img.shields.io/badge/Presentaci%C3%B3n-GitHub_Pages-0A0D12?logo=githubpages&logoColor=white)](https://borjabg.github.io/F1-2026-power-unit-ml/)
[![Simulador en vivo](https://img.shields.io/badge/Simulador_en_vivo-Streamlit-E10600?logo=streamlit&logoColor=white)](https://f1-2026-pu-ml.streamlit.app/)

Sistema *end-to-end* de Machine Learning y Aprendizaje por Refuerzo para analizar, modelar y optimizar la **gestión energética de las Unidades de Potencia de Fórmula 1 bajo el reglamento técnico FIA 2026** sobre los **23 Grandes Premios del calendario**.

> **Autor:** Borja (`BorjaBG`) · Proyecto Individual de Machine Learning (Bootcamp Data Science).  
> **Presentación interactiva:** [Ver presentación en GitHub Pages](https://borjabg.github.io/F1-2026-power-unit-ml/)  
> **Simulador interactivo en vivo:** [Abrir Simulador Pit-Wall en Streamlit](https://f1-2026-pu-ml.streamlit.app/)

---

## Problema y Contexto FIA 2026

En la F1 de 2026 desaparece el **MGU-H** y la potencia se reparte de forma casi equilibrada entre el motor térmico (**ICE ~400 kW**) y el motor eléctrico (**MGU-K hasta 350 kW**), con una batería útil de **4.0 MJ**, límites de recuperación por circuito (**8.5 MJ / 7.0 MJ** por vuelta, topes urbanos de **250 kW** *Rev1*), peso mínimo de **768 kg + combustible** y una curva estricta de recorte eléctrico (*derating*) a partir de **290 km/h** (extendida hasta **337–355 km/h** en modo *Override*).

El objetivo es construir un **pipeline *circuit-agnostic*** capaz de:
1. **Descubrir** sin etiquetas los modos físicos de operación de la PU a partir de telemetría real (`FastF1`).
2. **Predecir** el tiempo de cada micro-sector de `50 m` en circuitos jamás vistos mediante un **Gemelo Digital *Physics-Informed* (PIML) 100 % causal**.
3. **Optimizar** la estrategia de despliegue y regeneración eléctrica en una **carrera completa de 50 vueltas** con **PPO**, generando **ECU Lookup Tables 2D** y **mapas de calor de potencia (`kW`) sobre el trazado `(X, Y)`**.

---

## Arquitectura del Sistema (3 Fases)

```
Telemetría FastF1 2026 (22 GP · 520,715 micro-sectores de 50 m · geometría X, Y, Z)
        │
        ├──► Fase 1 · No Supervisado (PCA 6 PCs + KMeans k=6)
        │    Descubrimiento de los 6 regímenes físicos de la PU (Silhouette Test = 0.4793)
        │
        ├──► Fase 2 · Gemelo Digital PIML 100 % Causal (LightGBM + Forma A)
        │    Predice residuo físico (t_sector − 50/v_prev) sin variables endógenas
        │    MAE vuelta media en 22 GP = 0.99 % · Losail R22 zero-shot = 1.99 %
        │
        └──► Fase 3 · Optimización RL (MultiLapCircuit2026Env 50v + PPO)
             Reglas FIA 2026 completas + masa variable + brake-by-wire + IC 95 % (200 sims)
             Entregables: ECU Lookup Tables 2D + Mapas de calor kW sobre (X, Y)
```

---

## Resultados Clave (Validación en los 22 GP de 2026)

El modelo se entrena **únicamente con 7 circuitos en seco** (`Monza, Spa, Barcelona, Suzuka, Canadá, Hungría, Singapur` — `173,533` tramos) y se evalúa en **3 circuitos Test jamás vistos** (`Bakú, Silverstone, Mónaco` — `61,985` tramos), en **Losail R22 (*zero-shot*)** y en el resto de los **22 GP del calendario**.

### Resumen Global (Run v2 — PIML 100 % causal + Forma A + `0.35 / 7.0`)

| Métrica | Resultado | Detalle |
| --- | :---: | --- |
| **Clustering Fase 1 (`PCA + KMeans k=6`)** | `Silhouette 0.4793` | `94.8 %` varianza en 6 PCs · fit solo en 7 Train (`0.4681`) |
| **Gemelo PIML Causal (3 circuitos Test)** | `R² = 0.7837` | Ablación anti-*leakage*: `0.7837` causal vs `0.7839` con endógenas |
| **MAE de vuelta completa (22 GP)** | **`0.99 %`** | Bakú `1.74 %` · Silverstone `0.77 %` · Mónaco `1.92 %` · Losail *zero-shot* `1.99 %` |
| **Correlación vuelta entera pura (`50/t_step`)** | **`corr_v = 0.973`** | **`corr_p = 0.870`** en potencia neta aparente ($m \cdot v \cdot a_x$) sobre 22 GP |
| **Ganancia PPO vs *Eco* (50 vueltas)** | **`-3.90 s/vuelta`** | Mejora en **22/22 circuitos** (~`-195 s` en carrera) |
| **Sostenibilidad de batería (`0` tramos secos)** | **`20 / 22 GP`** | Solo Silverstone (`22`) y Losail (`26`) vs `>1,300` en *Equilibrado* |

![Resumen global 22 GP — Run v2](resources/img/overview_v2.png)

### Destacados por Circuito (Validación vs `LapTime` oficial de carrera)

| Circuito (Rol) | MAE vuelta PIML | PPO medio (50v) | Desv. vs Real med. | `corr_v` (pura) | `corr_p` (pura) | Sin bat. PPO |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bakú — R15** (*Test no visto*) | `1.74 %` | `103.91 s` | `-4.48 %` (`-1.27 %` vs p10) | `0.989` | `0.881` | `0` |
| **Silverstone — R09** (*Test no visto*) | `0.77 %` | `95.60 s` | `+0.33 %` | `0.981` | `0.909` | `22` |
| **Mónaco — R06** (*Test no visto · 250 kW*) | `1.92 %` | `76.04 s` | `-4.78 %` (`-1.14 %` vs p10) | `0.977` | `0.869` | `0` |
| **Monza — R13** (*Train · 7.0 MJ*) | `0.55 %` | `86.73 s` | **`+0.22 %`** | `0.988` | `0.912` | `0` |
| **Spa — R10** (*Train*) | `0.44 %` | `111.44 s` | **`-0.20 %`** | `0.992` | `0.919` | `0` |
| **Las Vegas — R21** (*Nuevo*) | `0.64 %` | `98.43 s` | **`+0.11 %`** | `0.985` | `0.758` | `0` |
| **Losail — R22** (*Zero-shot*) | `1.92 %` | `90.67 s` | `+1.95 %` | `0.977` | `0.917` | `26` |

---

## Visualizaciones de Ingeniería

### 1. Entregable por Circuito: ECU Lookup Table 2D, SoC (50 vueltas) y Mapa de Calor `(X, Y)` — Bakú (Test no visto)
![Bakú 3 paneles](resources/img/round_15_panels_v2.png)

### 2. Validación de Vuelta Completa: Potencia Neta Aparente ($m \cdot v \cdot a_x$) y Perfil de Velocidad REAL vs PPO
**Bakú (Test jamás visto — `corr_v = 0.989`, `corr_p = 0.881`):**
![Bakú vuelta entera real vs PPO](resources/img/round_15_lap_v2.png)

**Monza (`+0.22 %` vs mediana real — `corr_v = 0.988`, `corr_p = 0.912`):**
![Monza vuelta entera real vs PPO](resources/img/round_13_lap_v2.png)

---

## Estructura del Repositorio

```text
F1-2026-power-unit-ml/
├── .streamlit/
│   └── config.toml                   # Tema oscuro oficial Pit-Wall F1 2026
├── app.py                            # App web interactiva Streamlit (23 GP, What-if, animación PU)
├── src/
│   ├── data/
│   │   ├── train.csv                 # 7 circuitos Train (173,533 micro-sectores)
│   │   ├── test.csv                  # 3 circuitos Test jamás vistos (61,985 micro-sectores)
│   │   └── circuit_maps_2026.json    # Coordenadas (X, Y) reales de los 23 circuitos (73 KB)
│   ├── model/
│   │   ├── production/
│   │   │   ├── lgbm_surrogate_piml.joblib        # Modelo oficial PIML 100 % causal
│   │   │   ├── cluster_pipeline_mc.joblib        # Pipeline oficial Fase 1 (PCA + KMeans)
│   │   │   ├── sac_multicircuit_2026_actor.npz   # Actor SAC generalista en NumPy puro (257 KB)
│   │   │   └── sac_multicircuit_2026.zip         # Agente SAC generalista completo (SB3)
│   │   └── ...                                   # Modelos de iteraciones previas
│   ├── notebooks/
│   │   ├── final.ipynb                      # Pipeline completo Multi-Circuito (Fases 1, 2 y 3)
│   │   ├── predict_circuit.ipynb            # Simulador interactivo para cualquiera de los 23 GP
│   │   ├── experiment_continuous_rl.ipynb   # Experimento RL continuo (SAC/TD3/PPO + trail braking)
│   │   ├── experiment_multicircuit_rl.ipynb # Experimento agente SAC generalista (7 Train -> 16 Zero-Shot)
│   │   └── archive/                         # Iteraciones históricas / PoC iniciales (part 1..4)
│   ├── utils/
│   │   ├── geometry.py                      # Curva FIA derating, geometría (X,Y,Z) y Forma A
│   │   ├── surrogate.py                     # Carga y evaluación del gemelo digital PIML
│   │   ├── rl_env.py                        # Entorno MultiLapCircuit2026Env (discreto/continuo) + CI 95 %
│   │   ├── multicircuit_rl.py               # Entorno multi-circuito (15 obs con lookahead) + NumpySACActor
│   │   └── pu_widget.py                     # Reproductor SVG animado del monoplaza + mapa 2D en vivo
│   ├── config.py                            # Catálogo 23 GP, constantes FIA 2026 e hiperparámetros RL
│   ├── main.py                              # Script CLI (SAC continuo por defecto, TD3, PPO)
│   └── memoria.ipynb                        # Memoria técnica del proyecto (6 secciones)
├── resources/
│   └── img/                          # Figuras de alta resolución para README y presentación
├── requirements.txt                  # Dependencias de producción / Streamlit Cloud (sin PyTorch)
├── requirements-dev.txt              # Dependencias de entrenamiento RL, notebooks y FastF1
├── .env.example
└── README.md
```

---

## Instalación y Uso

### 1. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 2. Descargar el dataset completo de los 23 GP (opcional, sin F1TV)
El repositorio ya incluye `src/data/train.csv` y `src/data/test.csv`, lo que permite ejecutar directamente los **10 circuitos del split oficial** (`R03, R05, R06, R07, R09, R10, R11, R13, R15, R17`) sin descargar nada más ni tener cuenta de F1TV.

Para simular **cualquiera de los 23 Grandes Premios de 2026** (incluidos Losail R22, Abu Dhabi R23, Las Vegas R21, etc.) **sin necesidad de credenciales de F1TV**, descarga el archivo procesado `circuits_2026_all.parquet` (~24,2 MB, `545,768` micro-sectores) y colócalo en `data/processed/circuits_2026_all.parquet`:

- **Descarga desde navegador (Google Drive):** [circuits_2026_all.parquet](https://drive.google.com/file/d/1mzleWPeq-9FHxUW_72eddNPuZYoNVRTB/view?usp=drive_link)
- **Descarga directa desde terminal:**
```bash
mkdir -p data/processed
curl -L "https://drive.google.com/uc?export=download&id=1mzleWPeq-9FHxUW_72eddNPuZYoNVRTB" -o data/processed/circuits_2026_all.parquet
```

### 3. Ejecutar la simulación desde consola
El script carga automáticamente `data/processed/circuits_2026_all.parquet` (con respaldo en `src/data/*.csv` si no está presente), muestra los 23 circuitos de 2026, solicita el número de ronda por consola (`1-23`), evalúa el gemelo PIML, entrena el agente RL (por defecto **SAC continuo** `Box([-1, 1])` a `60,000` pasos con **frenada regenerativa proporcional**) y guarda la gráfica de vuelta completa en `resources/img/` sin requerir FastF1 ni F1TV:
```bash
python -m src.main
```
Ejemplos con parámetros CLI (`--round`, `--algo {sac,td3,ppo_cont,ppo}`, `--timesteps`, `--flat-braking`, `--no-plot`):
```bash
# SAC continuo (60k pasos) + frenada proporcional en Bakú (R15)
python -m src.main --round 15

# PPO discreto original (120k pasos, -350 kW planos en frenada)
python -m src.main --round 15 --algo ppo

# SAC continuo comparando con frenada plana (-350 kW)
python -m src.main --round 15 --algo sac --flat-braking
```

### 4. Simulador interactivo web (Streamlit)
La aplicación web despliega un **único agente SAC generalista** (entrenado estrictamente en los mismos 7 circuitos `TRAIN_ROUNDS` del PIML y evaluado *zero-shot* en los otros 16 GP, con inferencia en NumPy puro de `257 KB`), permitiendo explorar los **23 Grandes Premios**, escenarios *What-if* reglamentarios, la animación en vivo de la Unidad de Potencia 2026 sobre el mapa real del circuito y la validación frente a F1 real:

- **Versión pública online:** [https://f1-2026-pu-ml.streamlit.app/](https://f1-2026-pu-ml.streamlit.app/)
- **Ejecución local:**
```bash
streamlit run app.py
```

### 5. Notebooks interactivos
* **`src/notebooks/final.ipynb`**: entrenamiento completo, EDA, clustering 3D interactivo (Plotly), ablación anti-*leakage*, validación *zero-shot* en Losail y mapas `(X, Y)`.
* **`src/notebooks/predict_circuit.ipynb`**: selector de cualquiera de los 23 GP, comparativa de Tráfico 30 % + Modo *Override* y validación de vuelta completa real vs PPO.
* **`src/notebooks/experiment_continuous_rl.ipynb`**: estudio comparativo de control continuo (`SAC` vs `TD3` vs `PPO`), frenada regenerativa proporcional (*trail braking*), sandbox de hiperparámetros y validación física contra telemetría real.
* **`src/notebooks/experiment_multicircuit_rl.ipynb`**: entrenamiento y validación *zero-shot* del agente SAC generalista multi-circuito (15 observaciones con *lookahead* + contexto FIA).

---

## Limitaciones Honestas y Futuros Pasos

* **Mejoras post-presentación ya integradas:** control continuo de potencia (`Box([-1, 1])`) mediante **SAC / TD3 / PPO continuo** y **frenada regenerativa proporcional (*trail braking*)** en `src/`; **agente SAC generalista multi-circuito** (`7 Train -> 16 Zero-Shot`, `-0.059 s/v` en media frente a especialistas en los 4 GP *zero-shot* oficiales); *fallback* automático de calidad de telemetría `R -> Q` que resuelve el outlier de R11 Hungría (`78.02 s/v`, `0` pasos agotados); y **simulador web interactivo en Streamlit Cloud** con inferencia NumPy pura (`257 KB`).
* **Limitaciones actuales:** aire limpio sin degradación térmica de neumáticos; y amortiguación `0.7 / 0.3` de la velocidad de entrada entre micro-sectores para garantizar estabilidad numérica en 50 vueltas.
* **Futuros pasos:** inyección estocástica de **Safety Car / VSC** y tráfico real (matriz de riesgo por circuito); modelado de condiciones de lluvia (`INTERMEDIATE/WET`); vueltas oficiales por GP (~305 km); y filtrado adaptativo de vueltas limpias con regresión **Theil-Sen + IQR**.
