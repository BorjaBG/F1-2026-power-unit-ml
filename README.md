[Español](README.md) | [English](README.en.md)

# F1 2026 Power Unit ML — Optimización de Mapas Motor (*Circuit-Agnostic*)

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-PIML_Causal-2ECC71)
![RL](https://img.shields.io/badge/RL-SAC_Continuo_Zero--Shot-FF6F00)
![FastF1](https://img.shields.io/badge/Data-FastF1_2026_Telemetry-E10600)
[![Presentación](https://img.shields.io/badge/Presentaci%C3%B3n-GitHub_Pages-0A0D12?logo=githubpages&logoColor=white)](https://borjabg.github.io/F1-2026-power-unit-ml/)
[![Simulador en vivo](https://img.shields.io/badge/Simulador_en_vivo-Streamlit-E10600?logo=streamlit&logoColor=white)](https://f1-2026-pu-ml.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Sistema *end-to-end* de Machine Learning y Aprendizaje por Refuerzo para analizar, modelar y optimizar la **gestión energética de las Unidades de Potencia de Fórmula 1 bajo el reglamento técnico FIA 2026** sobre los **23 Grandes Premios del calendario**.

> **Simulador Pit-Wall en vivo (ES/EN):** [Abrir Simulador en Streamlit](https://f1-2026-pu-ml.streamlit.app/)  
> **Presentación interactiva (defensa académica):** [Ver en GitHub Pages](https://borjabg.github.io/F1-2026-power-unit-ml/)

---

## El Problema: Por qué la F1 2026 cambia las reglas de la energía

Con el reglamento técnico **FIA 2026**, la Fórmula 1 introduce el mayor cambio en unidades de potencia de la última década:

- **Desaparece el MGU-H** (recuperador térmico de gases de escape) y toda la recuperación eléctrica recae en el **MGU-K** en frenada y *super-clipping*.
- **Reparto casi 50/50 de potencia:** el motor térmico (**ICE ~400 kW**) convive con un motor eléctrico que casi triplica su potencia hasta los **350 kW**, alimentado por una batería útil de solo **4.0 MJ**.
- **Reglas estrictas de energía por circuito:** límites máximos de recuperación por vuelta (**8.5 MJ** en circuitos de alta recuperación y **7.0 MJ** en trazados rápidos como Monza o Silverstone), topes urbanos de **250 kW** (*Rev1* en Mónaco y Singapur), masa variable (**768 kg + 100 kg de combustible**) y una **curva obligatoria de recorte eléctrico (*derating*)** a partir de **290 km/h** hasta llegar a `0 kW` a **345 km/h**.

En estas condiciones, desplegar toda la potencia eléctrica sin criterio agota la batería a mitad de vuelta (provocando caídas bruscas de `350 kW` en plena recta), mientras que rodar demasiado conservador cuesta varios segundos por vuelta. El objetivo de este proyecto es resolver esa toma de decisiones mediante un **sistema *circuit-agnostic*** capaz de generalizar a circuitos jamás vistos durante el entrenamiento.

---

## Arquitectura General del Pipeline

El flujo completo transforma telemetría real de **FastF1 2026** (`23` Grandes Premios, `545,768` micro-sectores de `50 m`) en un mapa motor optimizado vuelta a vuelta sin depender del identificador del circuito:

```mermaid
flowchart LR
    A["Telemetría FastF1 2026\n(23 GPs · 545,768 tramos de 50 m)"] --> B["ETL & Geometría 3D (X, Y, Z)\ncurvatura, curvatura +150 m,\npendiente, contexto global"]
    B --> C["Fase 1 · No Supervisado\nPCA (6 PCs) + K-Means (k=6)\n6 regímenes físicos PU"]
    B --> D["Fase 2 · Gemelo Digital PIML\nLightGBM 100 % Causal\nResiduo: t_sector - 50/v_prev"]
    D --> E["Fase 3 · Entorno RL FIA 2026\nFísica MGU-K + SoC 0..4 MJ\n+ Fuel 100->0 kg + Derating"]
    E --> F["Control Óptimo RL\nv1: PPO Discreto (50v)\nv2/v3: SAC Continuo Zero-Shot"]
    F --> G["Entregables\nECU LUT 2D · Mapas (X,Y)\nSimulador Web Pit-Wall"]
```

### Cómo funciona cada fase por dentro

1. **Geometría universal en lugar de índice de curva (por qué es *circuit-agnostic*):**  
   Si un modelo usara el número de micro-sector (`0..118`), solo serviría para un circuito concreto. Aquí se sustituye por **geometría física calculada directamente desde coordenadas GPS `(X, Y, Z)`**: curvatura local, curvatura anticipada a `+150 m`, pendiente longitudinal, distancia relativa y dos descriptores globales del trazado (*Forma A*: porcentaje de recta y curvatura media). Así, el modelo entiende cualquier curva o recta nueva aunque jamás haya visto ese Gran Premio.
2. **Fase 1 — Descubrimiento de modos físicos sin etiquetas (`PCA + K-Means`):**  
   Ajustado estrictamente sobre los **7 circuitos de entrenamiento** (`Silhouette Train = 0.4681`, `Test no visto = 0.4793`), descubre de forma no supervisada los **6 regímenes reales de la Power Unit**: *Curva lenta*, *Despliegue pleno (< 290 km/h)*, *Recta en derating*, *Modo Override en carrera*, *Frenada regenerativa* y *Super-clipping real*.
3. **Fase 2 — Gemelo Digital *Physics-Informed ML* (PIML) 100 % causal (`LightGBM`):**  
   En lugar de predecir el tiempo del micro-sector desde cero (donde los árboles extrapolan mal la hipérbola $50 / v$ en curvas lentas como Mónaco), el modelo predice únicamente el **residuo físico** $\Delta t = t_{\text{real}} - 50 / v_{\text{prev}}$ usando exclusivamente variables causales previas al tramo (cero *data leakage*: sin velocidad actual ni etiquetas de clustering).
4. **Fase 3 — Optimización secuencial con Aprendizaje por Refuerzo (RL):**  
   El Gemelo Digital PIML se integra dentro de un entorno `Gymnasium` que simula la física longitudinal ($\Delta a = \Delta P / (m \cdot v)$), el *brake-by-wire*, el *derating* FIA `290–345 km/h`, el consumo de combustible y las restricciones de batería (`0..4 MJ`, límite de recarga por vuelta y sostenibilidad al cruzar meta).

### Bucle de decisión en cada micro-sector (`50 m`)

```mermaid
flowchart LR
    S["Estado actual (15 obs)\nvelocidad, SoC, lookahead +150/+400 m,\ndist. a frenada y límites FIA"] --> A["Agente SAC Continuo\n(Actor NumPy 257 KB)\nacción a en [-1, 1]"]
    A --> P["Física FIA 2026\nderating > 290 km/h · trail braking\nSoC 0..4 MJ · fuel 100->0 kg"]
    P --> T["Gemelo Digital PIML\nt_base + delta_a (MGU-K / ICE)\n-> tiempo y velocidad siguiente"]
    T -->|"micro-sector t + 1"| S
```

---

## Parte I — Proyecto Original (Hito Académico · Bootcamp Data Science)

Esta primera parte corresponde al proyecto desarrollado, documentado en [src/memoria.ipynb](src/memoria.ipynb) y defendido el **12 de diciembre de 2026** (con presentación interactiva en [GitHub Pages](https://borjabg.github.io/F1-2026-power-unit-ml/)).

### Diseño experimental y validación anti-*leakage*
- **Split estratificado por velocidad:** entrenamiento estricto en **7 circuitos en seco** (`Monza, Spa, Barcelona, Suzuka, Canadá, Hungría, Singapur` — `173,533` tramos) y evaluación ciega en **3 circuitos Test jamás vistos** (`Bakú` Alta, `Silverstone` Media, `Mónaco` Baja — `61,985` tramos), más **Losail R22 (*zero-shot*)** y el resto del calendario 2026.
- **Ablación anti-*leakage*:** se comprobó empíricamente que eliminar por completo variables endógenas (`cluster`, `real_clipping`, `real_override`) mantiene prácticamente intacta la capacidad predictiva (`R² = 0.7837` causal vs. `0.7839` con endógenas), demostrando que el Gemelo Digital aprende física real y no atajos estadísticos.
- **Control RL v1 (`MultiLapCircuit2026Env` + `PPO`):** agente entrenado circuito a circuito sobre carreras fijas de **50 vueltas** con espacio discreto `Discrete(3)` (*Ahorro/Clip*, *Equilibrado*, *Ataque*), frenada regenerativa fija (`-350 kW`) e intervalos de confianza al 95 % mediante 200 simulaciones estocásticas.

### Resultados del hito original (`Run v2` — PIML 100 % causal + PPO 50v)

| Métrica | Resultado | Detalle |
| --- | :---: | --- |
| **Clustering Fase 1 (`PCA + KMeans k=6`)** | `Silhouette 0.4793` | `94.8 %` varianza en 6 PCs · ajuste solo en 7 Train (`0.4681`) |
| **Gemelo PIML Causal (3 circuitos Test)** | `R² = 0.7837` | MAE vuelta media en 22 GP: **`0.99 %`** (Losail *zero-shot*: `1.99 %`) |
| **Correlación vuelta entera pura (`50 / t_step`)** | **`corr_v = 0.973`** | **`corr_p = 0.870`** en potencia neta aparente ($m \cdot v \cdot a_x$) sobre 22 GP |
| **Ganancia PPO vs. *Eco* (50 vueltas)** | **`-3.90 s/vuelta`** | Mejora en **22 / 22 circuitos** (~`-195 s` en carrera) |
| **Sostenibilidad de batería (`0` tramos secos)** | **`20 / 22 GP`** | Frente a `> 1,300` tramos agotados en estrategia *Equilibrado* |

### Destacados por circuito (validación frente a `LapTime` oficial de carrera)

| Circuito (Rol) | MAE vuelta PIML | PPO medio (50v) | Desv. vs. Real med. | `corr_v` (pura) | `corr_p` (pura) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Bakú — R15** (*Test no visto*) | `1.74 %` | `103.91 s` | `-4.48 %` (`-1.27 %` vs. p10) | `0.989` | `0.881` |
| **Silverstone — R09** (*Test no visto*) | `0.77 %` | `95.60 s` | `+0.33 %` | `0.981` | `0.909` |
| **Mónaco — R06** (*Test no visto · 250 kW*) | `1.92 %` | `76.04 s` | `-4.78 %` (`-1.14 %` vs. p10) | `0.977` | `0.869` |
| **Monza — R13** (*Train · 7.0 MJ*) | `0.55 %` | `86.73 s` | **`+0.22 %`** | `0.988` | `0.912` |
| **Spa — R10** (*Train*) | `0.44 %` | `111.44 s` | **`-0.20 %`** | `0.992` | `0.919` |
| **Las Vegas — R21** (*Nuevo*) | `0.64 %` | `98.43 s` | **`+0.11 %`** | `0.985` | `0.758` |
| **Losail — R22** (*Zero-shot*) | `1.92 %` | `90.67 s` | `+1.95 %` | `0.977` | `0.917` |

### Visualizaciones de ingeniería (Silverstone — Test jamás visto)

**1. Mapa de potencia MGU-K sobre trazado `(X, Y)`, evolución del SoC en carrera completa (52 vueltas FIA) y perfil continuo de última vuelta:**
![Silverstone 3 paneles Pit-Wall](resources/img/silverstone_panels_dark.png)

**2. Validación física de vuelta completa — Potencia neta aparente ($m \cdot v \cdot a_x$) y perfil de velocidad REAL vs. SAC Generalista (`r_v = 0.998`, `r_p = 0.988`):**
![Silverstone vuelta completa real vs SAC](resources/img/silverstone_lap_validation_dark.png)

---

## Parte II — Evolución a Producción y Mejoras Post-Entrega (Portfolio)

Tras la defensa académica, el proyecto se evolucionó para resolver las principales limitaciones de la versión v1 y desplegarlo como un producto interactivo real:

```mermaid
flowchart LR
    V1["v1 · Hito Académico\nPPO Discreto (3 acciones)\n22 modelos especialistas\n50 vueltas fijas"] --> V2["v2 · Control Continuo & Zero-Shot\nSAC Continuo Box(-1, 1) + Trail Braking\n1 único agente (7 Train -> 16 Zero-Shot)\nActor NumPy puro (257 KB)"]
    V2 --> V3["v3 · Producción & Pit-Wall App\nVueltas oficiales FIA (~305 km)\nConsumo dinámico (100 / race_laps kg/v)\nSimulador Web EN/ES + What-if ICE"]
```

### 1. Control continuo (`SAC / TD3 / PPO`) y frenada regenerativa proporcional (*trail braking*)
En lugar de elegir entre 3 escalones bruscos (`Ahorro / 50 % / 100 %`) con recarga plana `-350 kW`, el entorno se amplió a un espacio continuo **`Box([-1, 1])`** con modulación suave de potencia MGU-K y **frenada regenerativa proporcional** a la intensidad real de frenado en cada curva. En el benchmark comparativo (`experiment_continuous_rl.ipynb`), **SAC** superó a TD3 y PPO continuo en velocidad, estabilidad de batería y suavidad de entrega (`|Δp|`).

### 2. De 22 especialistas a 1 único agente SAC generalista *Zero-Shot* (`257 KB`)
Para eliminar la necesidad de re-entrenar un modelo por circuito, se diseñó `MultiCircuit2026Env` con **15 observaciones agnósticas al trazado**: estado físico actual + **horizonte anticipatorio (*lookahead*)** (`curvatura a +150 m`, `+400 m` y distancia a la próxima frenada) + **contexto reglamentario FIA** (`MJ/v` y `kW`).
- Entrenado **exclusivamente en los mismos 7 circuitos `TRAIN_ROUNDS`** (`100,000` pasos), generaliza ***zero-shot* a los otros 16 Grandes Premios** (incluidos los nuevos circuitos de 2026 como Madrid R14 o Abu Dhabi R23).
- En los 4 circuitos *zero-shot* oficiales (`Mónaco, Silverstone, Bakú, Catar`), el agente generalista superó en **`-0.059 s/v`** de media a los agentes especialistas entrenados circuito a circuito, con **`0` agotamientos de batería**.
- Sus pesos se exportaron a un actor en **NumPy puro (`sac_multicircuit_2026_actor.npz`, `257 KB`)**, eliminando la dependencia de PyTorch en el servidor web.

### 3. Distancias oficiales FIA (~305 km) y consumo dinámico de combustible
Se amplió el catálogo de los 23 GPs con las **vueltas oficiales FIA** (desde `44` vueltas en Spa hasta `78` en Mónaco) y se escaló el consumo de combustible a `100 / race_laps kg/v` (`1.28–2.27 kg/v`), garantizando llegar a meta con `0.000 kg` exactos en carrera completa sin distorsionar stints cortos.

### Comparativa cuantitativa de las 3 generaciones (`23 / 23` GPs)

| Generación | Control y Arquitectura | Distancia de Carrera | Modelos Necesarios | Desvío Medio Abs. vs. F1 Real | Pasos Sin Batería (23 GPs) | Circuitos a 0 Agotamientos |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **v1 (Académica)** | PPO Discreto (`Discrete(3)`), frenada plana | 50 vueltas fijas | 22 especialistas | `2.62 %` | `48` | `20 / 22` |
| **v2 (Generalista)** | SAC Continuo (`Box([-1, 1])`), trail braking | 50 vueltas fijas | **1 (`257 KB`)** | `2.45 %` | `7` | `22 / 23` |
| **v3 (Producción)** | SAC Continuo + vueltas FIA + fuel escalado | **Oficial FIA** | **1 (`257 KB`)** | **`2.27 %`** | **`4` (`-91.7 %`)** | **`22 / 23`** |

![Evolución cuantitativa v1 a v3 en los 23 GPs](resources/img/evolution_v1_v2_v3_dark.png)

### 4. Simulador Interactivo Pit-Wall en Streamlit Cloud (bilingüe `ES/EN`)
Desplegado en [https://f1-2026-pu-ml.streamlit.app/](https://f1-2026-pu-ml.streamlit.app/) (y en inglés directo vía [`?lang=en`](https://f1-2026-pu-ml.streamlit.app/?lang=en)), con estética Pit-Wall HUD adaptable a móvil:
- **Laboratorio *What-if* en vivo (< 1 s):** modifica el circuito (`23` GPs), número de vueltas, batería inicial, *trail braking*, recarga FIA (`5.0–9.5 MJ/v`), potencia MGU-K (`200–350 kW`) y **potencia del motor térmico ICE (`300–500 kW`)** sin re-entrenar.
- **4 pestañas de análisis:** *Telemetría de vuelta* (3 paneles sincronizados), *Power Unit en vivo* (diagrama SVG animado del V6 + turbo + MGU-K + batería sincronizado con el mapa 2D real del circuito), *Evolución de carrera* (con tabla comparativa de estrategias) y *Validación vs. F1 Real* (perfil de velocidad + histograma coloreado por ritmo).

### 5. Decisiones empíricas de alcance (qué se probó y se descartó con datos)
Cada posible ampliación adicional se validó experimentalmente antes de decidir si entraba en producción:
- **Alcance en seco (auditoría FastF1 de los 23 GPs 2026):** un escaneo completo de las 23 rondas (`R` y `Q`) mostró **`0` vueltas con neumático `WET`** en toda la temporada y solo **`657` vueltas con `INTERMEDIATE`** concentradas en prácticamente 2 trazados (`R20 São Paulo: 521`, `R16 Baréin: 122`, `R05 Canadá: 14`). Entrenar un modelo *zero-shot* multi-circuito en agua con solo 2 circuitos provocaría sobreajuste; se mantiene el alcance en seco debidamente justificado.
- **Safety Car / VSC + modo *Override* (prueba de estrés en 759 carreras):** evaluado sobre los 23 GPs con una matriz empírica de riesgo `2019–2024` heredada de [BorjaBG/F1Strategist](https://github.com/BorjaBG/F1Strategist). El agente SAC de producción ya resolvió el `95.7 %` de carreras Monte Carlo con SC a `0` agotamientos en *zero-shot*, mientras que un re-entrenamiento dedicado de 16 dimensiones aportó `< 0.01 %` en tiempo total de carrera a costa de perder ritmo en aire limpio (`+0.048 s/v`) y provocar agotamientos en Bakú. Se descartó de producción para evitar sobre-ingeniería.
- ***Fallback* automático de calidad (`R -> Q`):** si una ronda presenta telemetría de carrera degradada (ej. R11 Hungría), el entorno conmuta automáticamente a Clasificación (`Q`).

---

## Estructura del Repositorio

```text
F1-2026-power-unit-ml/
├── .streamlit/
│   └── config.toml                       # Tema oscuro oficial Pit-Wall F1 2026
├── app.py                                # Simulador web interactivo Streamlit (ES/EN)
├── presentacion/                         # Presentación interactiva HTML/SVG (GitHub Pages)
├── src/
│   ├── data/
│   │   ├── train.csv                     # 7 circuitos Train (173,533 micro-sectores)
│   │   ├── test.csv                      # 3 circuitos Test jamás vistos (61,985 micro-sectores)
│   │   └── circuit_maps_2026.json        # Coordenadas (X, Y) reales de los 23 circuitos (73 KB)
│   ├── model/
│   │   └── production/
│   │       ├── lgbm_surrogate_piml.joblib        # Modelo oficial PIML 100 % causal
│   │       ├── cluster_pipeline_mc.joblib        # Pipeline oficial Fase 1 (PCA + KMeans)
│   │       ├── sac_multicircuit_2026_actor.npz   # Actor SAC generalista en NumPy puro (257 KB)
│   │       └── sac_multicircuit_2026.zip         # Checkpoint completo SB3 del agente SAC
│   ├── notebooks/
│   │   ├── final.ipynb                           # Pipeline completo Multi-Circuito (Fases 1–3)
│   │   ├── predict_circuit.ipynb                 # Simulador interactivo de los 23 GP
│   │   ├── experiment_continuous_rl.ipynb        # Comparativa RL continuo (SAC/TD3/PPO + trail braking)
│   │   ├── experiment_multicircuit_rl.ipynb      # Entrenamiento SAC generalista (7 Train -> 16 Zero-Shot)
│   │   ├── experiment_race_laps.ipynb            # Vueltas oficiales FIA y benchmark v1/v2/v3
│   │   └── archive/                              # Iteraciones históricas / PoC iniciales (part 1..4)
│   ├── utils/
│   │   ├── geometry.py                   # Curva FIA derating, geometría 3D (X,Y,Z) y contexto global
│   │   ├── surrogate.py                  # Carga rápida PyArrow, tabla lookup PIML y evaluación
│   │   ├── rl_env.py                     # MultiLapCircuit2026Env, eval_policy unificado e IC 95 %
│   │   ├── multicircuit_rl.py            # MultiCircuit2026Env (15 obs + What-if ICE) y NumpySACActor
│   │   ├── pu_widget.py                  # Reproductor SVG animado del monoplaza + mapa 2D en vivo
│   │   └── i18n.py                       # Diccionario bilingüe ES/EN (133 claves)
│   ├── config.py                         # Catálogo 23 GP (con vueltas FIA) e hiperparámetros RL
│   ├── main.py                           # Script CLI (SAC por defecto, TD3, PPO, flag --laps)
│   └── memoria.ipynb                     # Memoria técnica del proyecto (6 secciones)
├── resources/
│   └── img/                              # Figuras de alta resolución para README y presentación
├── requirements.txt                      # Dependencias de producción / Streamlit Cloud (sin PyTorch)
├── requirements-dev.txt                  # Dependencias de entrenamiento RL, notebooks y FastF1
├── .env.example
├── README.md                             # Documentación principal (español)
└── README.en.md                          # Documentación en inglés
```

---

## Instalación y Uso

### 1. Instalar dependencias
Solo para el simulador web e inferencia (ligero, sin PyTorch):
```bash
pip install -r requirements.txt
```
Para entrenamiento RL completo, experimentos CLI y notebooks:
```bash
pip install -r requirements-dev.txt
```

### 2. Descargar el dataset completo de los 23 GP (opcional, sin F1TV)
El repositorio ya incluye `src/data/train.csv` y `src/data/test.csv`, permitiendo ejecutar directamente los **10 circuitos del split oficial** sin descargas externas. Para simular **los 23 Grandes Premios de 2026** en local sin credenciales de F1TV, descarga `circuits_2026_all.parquet` (~24,2 MB, `545,768` micro-sectores) y colócalo en `data/processed/circuits_2026_all.parquet` (la app de Streamlit lo descarga automáticamente si falta):

- **Descarga desde navegador (Google Drive):** [circuits_2026_all.parquet](https://drive.google.com/file/d/1mzleWPeq-9FHxUW_72eddNPuZYoNVRTB/view?usp=drive_link)
- **Descarga directa desde terminal:**
```bash
mkdir -p data/processed
curl -L "https://drive.google.com/uc?export=download&id=1mzleWPeq-9FHxUW_72eddNPuZYoNVRTB" -o data/processed/circuits_2026_all.parquet
```

### 3. Ejecutar el simulador web en local
```bash
streamlit run app.py
```

### 4. Ejecutar desde consola (CLI)
```bash
# Selector interactivo de circuito (1-23)
python -m src.main

# SAC continuo en Bakú (R15, 51 vueltas oficiales FIA)
python -m src.main --round 15

# Personalizando algoritmo (sac, td3, ppo_cont, ppo) o número de vueltas
python -m src.main --round 15 --algo sac --laps 51
python -m src.main --round 15 --algo ppo --flat-braking
```
