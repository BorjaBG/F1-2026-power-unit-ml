[Español](README.md) | [English](README.en.md)

# F1 2026 Power Unit ML — Circuit-Agnostic Engine Map Optimization

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Causal_PIML-2ECC71)
![RL](https://img.shields.io/badge/RL-Continuous_SAC_Zero--Shot-FF6F00)
![FastF1](https://img.shields.io/badge/Data-FastF1_2026_Telemetry-E10600)
[![Presentation](https://img.shields.io/badge/Presentation-GitHub_Pages-0A0D12?logo=githubpages&logoColor=white)](https://borjabg.github.io/F1-2026-power-unit-ml/)
[![Live Simulator](https://img.shields.io/badge/Live_Simulator-Streamlit-E10600?logo=streamlit&logoColor=white)](https://f1-2026-pu-ml.streamlit.app/?lang=en)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

End-to-end Machine Learning and Reinforcement Learning system designed to analyze, model, and optimize **Formula 1 Power Unit energy management under the FIA 2026 technical regulations** across all **23 Grands Prix of the calendar**.

> **Live Pit-Wall Simulator (EN/ES):** [Open Simulator on Streamlit](https://f1-2026-pu-ml.streamlit.app/?lang=en)  
> **Interactive Presentation (academic defense):** [View Slides on GitHub Pages](https://borjabg.github.io/F1-2026-power-unit-ml/)

---

## The Problem: Why FIA 2026 Changes Energy Management

Under the **FIA 2026** technical regulations, Formula 1 introduces its biggest powertrain shift in over a decade:

- **No more MGU-H:** exhaust thermal energy recovery is removed, leaving the **MGU-K** as the sole electrical harvesting unit under braking and *super-clipping*.
- **Near 50/50 power split:** the internal combustion engine (**ICE ~400 kW**) works alongside an electric motor nearly tripled in output to **350 kW**, fed by a usable battery of just **4.0 MJ**.
- **Strict per-circuit energy rules:** lap harvesting caps (**8.5 MJ** on high-recovery circuits and **7.0 MJ** on fast tracks such as Monza or Silverstone), urban **250 kW** *Rev1* caps (Monaco and Singapore), variable car mass (**768 kg + 100 kg fuel**), and a mandatory **electric derating ramp** from **290 km/h** down to `0 kW` at **345 km/h**.

Deploying electric power aggressively drains the battery mid-lap (causing an abrupt `350 kW` power drop on full-throttle straights), whereas overly conservative harvesting costs several seconds per lap. This project tackles that sequential control problem with a **circuit-agnostic pipeline** capable of generalizing to unseen tracks.

---

## End-to-End Pipeline Architecture

The system transforms real **FastF1 2026** telemetry (`23` Grands Prix, `545,768` micro-sectors of `50 m`) into optimized lap-by-lap engine maps without relying on circuit IDs:

```mermaid
flowchart LR
    A["FastF1 2026 Telemetry\n(23 GPs · 545,768 50 m sectors)"] --> B["ETL & 3D Geometry (X, Y, Z)\ncurvature, curvature +150 m,\nslope, global track context"]
    B --> C["Stage 1 · Unsupervised\nPCA (6 PCs) + K-Means (k=6)\n6 physical PU regimes"]
    B --> D["Stage 2 · PIML Digital Twin\n100 % Causal LightGBM\nResidual: t_sector - 50/v_prev"]
    D --> E["Stage 3 · FIA 2026 RL Env\nMGU-K physics + SoC 0..4 MJ\n+ Fuel 100->0 kg + Derating"]
    E --> F["Optimal RL Control\nv1: Discrete PPO (50 laps)\nv2/v3: Continuous Zero-Shot SAC"]
    F --> G["Deliverables\n2D ECU LUTs · (X,Y) Heatmaps\nLive Pit-Wall Web Simulator"]
```

### How each stage works under the hood

1. **Universal track geometry instead of sector indices (why it is circuit-agnostic):**  
   Using a raw `micro_sector` index (`0..118`) ties a model to a single circuit. Here it is replaced by **physical geometry derived directly from GPS `(X, Y, Z)` coordinates**: local curvature, `+150 m` lookahead curvature, longitudinal slope, relative lap distance, and two global track descriptors (straight-line ratio and mean curvature). This lets the model interpret any unseen corner or straight.
2. **Stage 1 — Label-free physical mode discovery (`PCA + K-Means`):**  
   Fit strictly on the **7 training circuits** (`Train Silhouette = 0.4681`, `Unseen Test = 0.4793`), it discovers the **6 physical Power Unit regimes**: *Slow corner*, *Full deployment (< 290 km/h)*, *Derating straight*, *Race Override*, *Regenerative braking*, and *True super-clipping*.
3. **Stage 2 — 100 % Causal Physics-Informed ML (PIML) Digital Twin (`LightGBM`):**  
   Instead of predicting sector time from scratch (where tree models struggle to extrapolate the $50 / v$ hyperbola into slow corners like Monaco), the model predicts only the **physical residual** $\Delta t = t_{\text{real}} - 50 / v_{\text{prev}}$ using strictly causal pre-sector features (zero data leakage: no current speed or clustering labels).
4. **Stage 3 — Sequential optimization via Reinforcement Learning (RL):**  
   The PIML Digital Twin powers a custom `Gymnasium` environment modeling longitudinal kinematics ($\Delta a = \Delta P / (m \cdot v)$), *brake-by-wire*, FIA `290–345 km/h` derating, fuel mass burn, and battery constraints (`0..4 MJ`, per-lap harvest cap, and finish-line sustainability).

### Closed-loop decision cycle per `50 m` micro-sector

```mermaid
flowchart LR
    S["Current State (15 obs)\nspeed, SoC, lookahead +150/+400 m,\ndist. to braking & FIA caps"] --> A["Continuous SAC Agent\n(257 KB Pure NumPy)\naction a in [-1, 1]"]
    A --> P["FIA 2026 Physics\nderating > 290 km/h · trail braking\nSoC 0..4 MJ · fuel 100->0 kg"]
    P --> T["PIML Digital Twin\nt_base + delta_a (MGU-K / ICE)\n-> sector time & next speed"]
    T -->|"micro-sector t + 1"| S
```

---

## Part I — Original Project (Academic Milestone · Data Science Bootcamp)

This first part covers the core project developed, documented in [src/memoria.ipynb](src/memoria.ipynb), and defended on **December 12, 2026** (with interactive slides on [GitHub Pages](https://borjabg.github.io/F1-2026-power-unit-ml/)).

### Experimental design & anti-leakage validation
- **Speed-stratified circuit split:** trained strictly on **7 dry circuits** (`Monza, Spa, Barcelona, Suzuka, Canada, Hungary, Singapore` — `173,533` micro-sectors) and evaluated blind on **3 unseen Test tracks** (`Baku` High, `Silverstone` Medium, `Monaco` Low — `61,985` micro-sectors), plus **Losail R22 (zero-shot)** and the rest of the 2026 calendar.
- **Anti-leakage ablation:** removing all endogenous variables (`cluster`, `real_clipping`, `real_override`) kept test accuracy virtually unchanged (`R² = 0.7837` causal vs. `0.7839` with endogenous features), proving the Digital Twin learns physical dynamics rather than statistical shortcuts.
- **RL v1 baseline (`MultiLapCircuit2026Env` + `PPO`):** per-circuit agents trained over fixed **50-lap races** with discrete actions `Discrete(3)` (*Save/Clip*, *Balanced*, *Attack*), flat `-350 kW` regen braking, and 95 % confidence intervals across 200 stochastic race simulations.

### Original milestone results (`Run v2` — 100 % Causal PIML + 50-Lap PPO)

| Metric | Result | Details |
| --- | :---: | --- |
| **Stage 1 Clustering (`PCA + KMeans k=6`)** | `Silhouette 0.4793` | `94.8 %` variance in 6 PCs · fit strictly on 7 Train tracks (`0.4681`) |
| **Causal PIML Twin (3 unseen Test tracks)** | `R² = 0.7837` | Mean full-lap MAE across 22 GPs: **`0.99 %`** (Losail zero-shot: `1.99 %`) |
| **Pure Full-Lap Correlation (`50 / t_step`)** | **`corr_v = 0.973`** | **`corr_p = 0.870`** on apparent net power ($m \cdot v \cdot a_x$) across 22 GPs |
| **PPO Gain vs. *Eco* (50 laps)** | **`-3.90 s/lap`** | Improvement on **22 / 22 circuits** (~`-195 s` over race distance) |
| **Battery Sustainability (`0` depleted steps)** | **`20 / 22 GPs`** | Compared to `> 1,300` depleted steps in the *Balanced* baseline |

### Circuit highlights (validation vs. official 2026 race `LapTime`)

| Circuit (Role) | PIML Lap MAE | PPO Avg (50 laps) | Dev. vs. Real Median | `corr_v` (pure) | `corr_p` (pure) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Baku — R15** (*Unseen Test*) | `1.74 %` | `103.91 s` | `-4.48 %` (`-1.27 %` vs. p10) | `0.989` | `0.881` |
| **Silverstone — R09** (*Unseen Test*) | `0.77 %` | `95.60 s` | `+0.33 %` | `0.981` | `0.909` |
| **Monaco — R06** (*Unseen Test · 250 kW*) | `1.92 %` | `76.04 s` | `-4.78 %` (`-1.14 %` vs. p10) | `0.977` | `0.869` |
| **Monza — R13** (*Train · 7.0 MJ*) | `0.55 %` | `86.73 s` | **`+0.22 %`** | `0.988` | `0.912` |
| **Spa — R10** (*Train*) | `0.44 %` | `111.44 s` | **`-0.20 %`** | `0.992` | `0.919` |
| **Las Vegas — R21** (*New*) | `0.64 %` | `98.43 s` | **`+0.11 %`** | `0.985` | `0.758` |
| **Losail — R22** (*Zero-Shot*) | `1.92 %` | `90.67 s` | `+1.95 %` | `0.977` | `0.917` |

### Engineering visualizations (Silverstone — Unseen Test)

**1. MGU-K power map on track `(X, Y)`, full-race SoC evolution (52 official FIA laps) & final-lap continuous power profile:**
![Silverstone 3-panel Pit-Wall summary](resources/img/silverstone_panels_dark.png)

**2. Full-lap physical validation — Apparent net power ($m \cdot v \cdot a_x$) & speed profile (Real F1 2026 vs. Generalist SAC, `r_v = 0.998`, `r_p = 0.988`):**
![Silverstone full lap real vs SAC](resources/img/silverstone_lap_validation_dark.png)

---

## Part II — Production Evolution & Post-Defense Upgrades (Portfolio)

After the academic defense, the system was upgraded to address the limitations of v1 and ship as a real-time interactive simulator:

```mermaid
flowchart LR
    V1["v1 · Academic Milestone\nDiscrete PPO (3 actions)\n22 specialist models\nFixed 50 laps"] --> V2["v2 · Continuous & Zero-Shot\nContinuous SAC Box(-1, 1) + Trail Braking\nSingle generalist (7 Train -> 16 Zero-Shot)\nPure NumPy actor (257 KB)"]
    V2 --> V3["v3 · Production & Pit-Wall App\nOfficial FIA race laps (~305 km)\nDynamic fuel burn (100 / race_laps kg/lap)\nBilingual EN/ES Web App + ICE What-if"]
```

### 1. Continuous control (`SAC / TD3 / PPO`) & proportional regenerative braking (*trail braking*)
Instead of 3 coarse action steps (`Save / 50 % / 100 %`) with flat `-350 kW` braking regen, the environment was extended to a continuous **`Box([-1, 1])`** action space with smooth MGU-K modulation and **proportional regenerative braking** scaled to actual corner braking intensity. In the controlled benchmark (`experiment_continuous_rl.ipynb`), **SAC** outperformed TD3 and continuous PPO on pace, battery stability, and power delivery smoothness (`|Δp|`).

### 2. From 22 specialists to 1 generalist Zero-Shot SAC agent (`257 KB`)
To eliminate per-circuit retraining, `MultiCircuit2026Env` was built around **15 track-agnostic observations**: physical state + **anticipatory lookahead** (`curvature at +150 m`, `+400 m`, and distance to the next braking zone) + **FIA regulatory context** (`MJ/lap` and `kW`).
- Trained **exclusively on the same 7 `TRAIN_ROUNDS` circuits** (`100,000` steps), it generalizes **zero-shot to the remaining 16 Grands Prix** (including new 2026 circuits such as Madrid R14 and Abu Dhabi R23).
- Across the 4 official zero-shot circuits (`Monaco, Silverstone, Baku, Qatar`), the single generalist beat per-circuit specialist agents by **`-0.059 s/lap`** on average with **`0` battery depletions**.
- Policy weights were exported to a **pure NumPy actor (`sac_multicircuit_2026_actor.npz`, `257 KB`)**, removing PyTorch from the web deployment footprint.

### 3. Official FIA race distances (~305 km) & dynamic fuel burn
The 23-GP catalog was extended with **official FIA race lap counts** (from `44` laps at Spa to `78` at Monaco) and dynamic fuel burn (`100 / race_laps kg/lap`, ranging `1.28–2.27 kg/lap`), ensuring cars cross the finish line at `0.000 kg` on full race distance while keeping realistic per-lap burn during short stints.

### Quantitative 3-generation benchmark (`23 / 23` GPs)

| Generation | Control & Architecture | Race Distance | Models Needed | Mean Abs. Dev. vs. Real F1 | Total Depleted Steps (23 GPs) | Circuits at 0 Depleted |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| **v1 (Academic)** | Discrete PPO (`Discrete(3)`), flat braking | Fixed 50 laps | 22 specialists | `2.62 %` | `48` | `20 / 22` |
| **v2 (Generalist)** | Continuous SAC (`Box([-1, 1])`), trail braking | Fixed 50 laps | **1 (`257 KB`)** | `2.45 %` | `7` | `22 / 23` |
| **v3 (Production)** | Continuous SAC + FIA laps + scaled fuel burn | **Official FIA** | **1 (`257 KB`)** | **`2.27 %`** | **`4` (`-91.7 %`)** | **`22 / 23`** |

![Quantitative v1 to v3 evolution across 23 GPs](resources/img/evolution_v1_v2_v3_dark.png)

### 4. Live Interactive Pit-Wall Simulator on Streamlit Cloud (`EN/ES`)
Live at [https://f1-2026-pu-ml.streamlit.app/?lang=en](https://f1-2026-pu-ml.streamlit.app/?lang=en) (Spanish default at [https://f1-2026-pu-ml.streamlit.app/](https://f1-2026-pu-ml.streamlit.app/)), featuring a responsive Pit-Wall HUD:
- **Real-time *What-if* Lab (< 1 s):** vary circuit (`23` GPs), lap count, initial battery SoC, *trail braking*, FIA harvest cap (`5.0–9.5 MJ/lap`), max MGU-K output (`200–350 kW`), and **max ICE power (`300–500 kW`)** with zero retraining.
- **4 focused tabs:** *Lap Telemetry* (3 synchronized panels), *Live Power Unit* (animated V6 + turbo + MGU-K + battery SVG synced side-by-side with the real 2D track map), *Race Evolution* (with strategy comparison table), and *Real F1 Validation* (speed trace + pace-colored lap time histogram).

### 5. Empirical scope decisions (what was tested and intentionally excluded)
Every candidate feature was stress-tested against real data before deciding whether it belonged in production:
- **Dry-weather scope (23-GP FastF1 audit):** a full scan of all 23 rounds of 2026 (`R` and `Q`) found **`0` `WET` tyre laps** all season and only **`657` `INTERMEDIATE` laps** concentrated in effectively 2 tracks (`R20 São Paulo: 521`, `R16 Bahrain: 122`, `R05 Canada: 14`). Training a multi-circuit zero-shot wet model on 2 tracks would severely overfit; the dry-weather scope is intentionally preserved.
- **Safety Car / VSC + Override tactical mode (759-race stress test):** evaluated across all 23 GPs with an empirical `2019–2024` SC/VSC risk matrix inherited from [BorjaBG/F1Strategist](https://github.com/BorjaBG/F1Strategist). The production generalist SAC already handled `95.7 %` of Monte Carlo SC races with `0` depleted steps zero-shot, whereas a dedicated 16-dim retrain added `< 0.01 %` full-race time impact while degrading clean-air pace (`+0.048 s/lap`) and causing depletions in Baku. Deliberately excluded to avoid over-engineering.
- **Automatic quality fallback (`R -> Q`):** rounds with degraded race telemetry (e.g., R11 Hungary) automatically fall back to Qualifying (`Q`).

---

## Repository Structure

```text
F1-2026-power-unit-ml/
├── .streamlit/
│   └── config.toml                       # Pit-Wall dark theme configuration
├── app.py                                # Interactive Streamlit Pit-Wall simulator (EN/ES)
├── presentacion/                         # Interactive HTML/SVG presentation (GitHub Pages)
├── src/
│   ├── data/
│   │   ├── train.csv                     # 7 Train circuits (173,533 micro-sectors)
│   │   ├── test.csv                      # 3 unseen Test circuits (61,985 micro-sectors)
│   │   └── circuit_maps_2026.json        # Real normalized (X, Y) coordinates for 23 GPs (73 KB)
│   ├── model/
│   │   └── production/
│   │       ├── lgbm_surrogate_piml.joblib        # Official 100 % causal PIML Digital Twin
│   │       ├── cluster_pipeline_mc.joblib        # Official Stage 1 pipeline (PCA + KMeans)
│   │       ├── sac_multicircuit_2026_actor.npz   # Pure NumPy generalist SAC actor (257 KB)
│   │       └── sac_multicircuit_2026.zip         # Full SB3 generalist SAC checkpoint
│   ├── notebooks/
│   │   ├── final.ipynb                           # End-to-end Multi-Circuit pipeline (Stages 1–3)
│   │   ├── predict_circuit.ipynb                 # Interactive 23-GP simulator & validation
│   │   ├── experiment_continuous_rl.ipynb        # Continuous RL benchmark (SAC/TD3/PPO + trail braking)
│   │   ├── experiment_multicircuit_rl.ipynb      # Generalist SAC training (7 Train -> 16 Zero-Shot)
│   │   ├── experiment_race_laps.ipynb            # Official FIA race laps & v1/v2/v3 benchmark
│   │   └── archive/                              # Early PoC iterations (Monza & parts 1–4)
│   ├── utils/
│   │   ├── geometry.py                   # FIA derating curve, 3D geometry (X,Y,Z) & global context
│   │   ├── surrogate.py                  # Fast PyArrow circuit loader, PIML lookup & evaluation
│   │   ├── rl_env.py                     # MultiLapCircuit2026Env, unified eval_policy & 95 % CI
│   │   ├── multicircuit_rl.py            # MultiCircuit2026Env (15 obs + ICE What-if) & NumpySACActor
│   │   ├── pu_widget.py                  # Live animated 2026 Power Unit SVG + 2D circuit map
│   │   └── i18n.py                       # Bilingual EN/ES localization dictionary (133 keys)
│   ├── config.py                         # 23-GP catalog (with FIA race laps) & RL hyperparameters
│   ├── main.py                           # CLI entrypoint (SAC default, TD3, PPO, --laps flag)
│   └── memoria.ipynb                     # Technical project report (6 sections)
├── resources/
│   └── img/                              # High-resolution figures for README & presentation
├── requirements.txt                      # Production / Streamlit Cloud dependencies (no PyTorch)
├── requirements-dev.txt                  # RL training, Jupyter notebooks & FastF1 dependencies
├── .env.example
├── README.md                             # Main documentation (Spanish)
└── README.en.md                          # English documentation
```

---

## Installation & Usage

### 1. Install dependencies
For the web simulator and inference only (lightweight, no PyTorch):
```bash
pip install -r requirements.txt
```
For full RL training, CLI experiments, and Jupyter notebooks:
```bash
pip install -r requirements-dev.txt
```

### 2. Download the full 23-GP dataset (optional, no F1TV required)
The repository already includes `src/data/train.csv` and `src/data/test.csv`, enabling immediate execution on the **10 official split circuits** without external downloads. To simulate **all 23 Grands Prix of 2026** locally without F1TV credentials, download `circuits_2026_all.parquet` (~24.2 MB, `545,768` rows) and place it in `data/processed/circuits_2026_all.parquet` (the Streamlit app downloads it automatically if missing):

- **Browser download (Google Drive):** [circuits_2026_all.parquet](https://drive.google.com/file/d/1mzleWPeq-9FHxUW_72eddNPuZYoNVRTB/view?usp=drive_link)
- **Terminal download:**
```bash
mkdir -p data/processed
curl -L "https://drive.google.com/uc?export=download&id=1mzleWPeq-9FHxUW_72eddNPuZYoNVRTB" -o data/processed/circuits_2026_all.parquet
```

### 3. Run the web simulator locally
```bash
streamlit run app.py
```

### 4. Run from the command line (CLI)
```bash
# Interactive circuit selector (1-23)
python -m src.main

# Continuous SAC on Baku (R15, official 51 FIA laps)
python -m src.main --round 15

# Custom algorithm (sac, td3, ppo_cont, ppo) or lap count
python -m src.main --round 15 --algo sac --laps 51
python -m src.main --round 15 --algo ppo --flat-braking
```
