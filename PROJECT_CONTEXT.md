# Contexto Maestro del Proyecto: `F1-2026-power-unit-ml`

> **Instrucción para asistentes de IA:** Este documento contiene todo el contexto técnico, académico y arquitectónico del proyecto. Léelo por completo antes de proponer código, arquitecturas o análisis. Mantén coherencia estricta con las restricciones del temario, la normativa FIA 2026 y la estructura del repositorio.

---

## 1. Perfil del Desarrollador y Contexto Académico

- **Autor / Usuario:** Borja (`BorjaBG`)
- **Formación previa:** Curso de Especialización en Inteligencia Artificial y Big Data.
- **Formación actual:** Bootcamp de Data Science.
- **Propósito del proyecto:** Proyecto Individual de Machine Learning (correspondiente al hito **3.8: Proyecto Individual - ML**, aunque el alumno cursará **todo el Módulo 3 completo** antes de su entrega final).
- **Idioma de trabajo:** Español para explicaciones, documentación y notebooks; inglés para nombres de variables, funciones, archivos y commits.

### Stack Técnico Cubierto en el Bootcamp

Cualquier solución propuesta debe apoyarse en las herramientas y algoritmos de este temario:

1. **Módulo 1 (Programación):** Python, colecciones, funciones, Programación Orientada a Objetos (POO).
2. **Módulo 2 (Análisis y Datos):** NumPy, Pandas, Fundamentos Estadísticos, Fuentes de Datos (APIs), Visualización (Matplotlib/Seaborn), Bases de Datos, BI y Data Wrangling.
3. **Módulo 3 (Machine Learning e IA):**
   - _Supervisado Clásico:_ Regresión Lineal, Regresión Polinómica, Regularización (Ridge/Lasso), Clasificación y Regresión Logística, Árboles de Decisión, Ensamblados (Bagging y Boosting: Random Forest, XGBoost, LightGBM), KNN, SVM.
   - _Ingeniería de ML:_ Pipelines de Scikit-Learn, Hiperparametrización (`GridSearchCV` / `RandomizedSearchCV`), Selección de variables.
   - _No Supervisado:_ Clustering (K-Means, DBSCAN, GMM), Reducción de Dimensionalidad (PCA).
   - _Deep Learning y Avanzado:_ Fundamentos de Redes Neuronales (MLP), Computer Vision (CV), NLP, Series Temporales y RNN (LSTM/GRU), Aprendizaje por Refuerzo (RL) e IA Generativa.

---

## 2. Objetivo y Visión del Proyecto

- **Repositorio GitHub:** `BorjaBG/F1-2026-power-unit-ml`
- **Tema:** Análisis, ingeniería inversa y optimización de **Mapas Motor (gestión energética de la Unidad de Potencia)** en la Fórmula 1 bajo el reglamento técnico de **2026**.
- **Problema de negocio / ingeniería:** En la F1 de 2026, un mapa motor ya no regula solo el motor de combustión (ICE), sino la estrategia óptima de despliegue y regeneración eléctrica entre el ICE y el MGU-K a lo largo de una vuelta. Dado que la batería tiene una capacidad limitada y existen curvas estrictas de recorte de potencia (_derating_) por velocidad, los equipos utilizan Machine Learning para simular el comportamiento del coche y encontrar la política óptima de despliegue energético.

---

## 3. Marco Físico y Reglamentario (FIA F1 2026)

Toda ingeniería de características (_Feature Engineering_) y entorno de simulación debe respetar las especificaciones de las Unidades de Potencia de 2026:

- **Eliminación del MGU-H:** Toda la recuperación energética proviene de la frenada o del _super-clipping_ en recta a través del MGU-K.
- **Reparto de Potencia (aproximadamente equilibrado, no 50/50 exacto):**
  - Motor de Combustión Interna (ICE): $\approx 400\text{ kW}$ ($\sim 536\text{ CV}$).
  - Motor Eléctrico (MGU-K): hasta $350\text{ kW}$ ($\sim 469\text{ CV}$).
  - Nota: el reparto real es $\sim$53/47; la cifra "~50/50" es una licencia narrativa, no un dato de cálculo.
- **Peso Mínimo 2026 y *Brake-by-Wire*:** Peso mínimo FIA 2026 sin combustible (con piloto) de **$768\text{ kg}$** (frente a los $798\text{ kg}$ de 2024), más masa variable de combustible ($0\text{–}110\text{ kg}$, impacto $\approx 0.03\text{ s/kg}$ por vuelta). En frenada, el sistema *brake-by-wire* sustituye freno hidráulico trasero por regeneración del MGU-K (hasta $-350\text{ kW}$) sin añadir frenada extra respecto al perfil base.
- **Límites Energéticos de Batería (ES) y Ajustes por Circuito (Art. C5.2.8 / C5.2.10):**
  - Capacidad máxima útil de almacenamiento: $4\text{ MJ}$ por ciclo.
  - Energía máxima recuperable por vuelta: estándar $8.5\text{ MJ}$ en carrera (hasta $9.0\text{ MJ}$ en callejeros/`Q`), con recortes específicos de la FIA en circuitos rápidos o con poca frenada ($7.0\text{ MJ}$ en Monza y Silverstone; $5.0\text{ MJ}$ en Monza `Q`) y topes urbanos de potencia *Rev1* (ej. $250\text{ kW}$ en Mónaco/Singapur).
- **Curva Oficial de _Derating_ del MGU-K (Modo Estándar):**
  La potencia eléctrica máxima permitida $P_{\text{MGU-K, max}}(v)$ decae linealmente con la velocidad instantánea $v$ (en $\text{km/h}$):
  $$P_{\text{MGU-K, max}}(v) = \begin{cases} 350\text{ kW} & \text{si } v \le 290 \\ 1800 - 5v\text{ kW} & \text{si } 290 < v < 340 \\ 6900 - 20v\text{ kW} & \text{si } 340 \le v \le 345 \\ 0\text{ kW} & \text{si } v > 345 \end{cases}$$
- **Modo _Override_ (Adelantamiento):** Sustituye al antiguo DRS. Cuando un piloto está a menos de $1\text{ segundo}$ del coche precedente en el punto de detección, se elimina el recorte temprano de los $290\text{ km/h}$, permitiendo mantener los $350\text{ kW}$ completos hasta los $337\text{ km/h}$ y cortando a $0\text{ kW}$ a los $355\text{ km/h}$.

---

## 4. Arquitectura del Sistema (Pipeline en 3 Fases)

El proyecto integra distintas técnicas del Módulo 3 en un flujo modular y progresivo:

### Fase 1: Descubrimiento de Modos Motor Reales (No Supervisado)

- **Datos:** Telemetría real de Grandes Premios de la temporada 2026 extraída mediante la librería Python **`fastf1`** (`Speed`, `RPM`, `nGear`, `Throttle`, `Brake`, `Distance`, `DRS/Aero`).
- **Feature Engineering:** Cálculo de aceleración longitudinal $a_x = \frac{\Delta v}{\Delta t}$, comparación con la envolvente teórica de $350\text{ kW}$, detección de _super-clipping_ (caída de aceleración con acelerador al $100\%$) y segmentación de vueltas en micro-sectores (ej. tramos de $50\text{ m}$).
- **Modelado (Módulos 3.9 y 3.10):** Reducción de dimensionalidad con **PCA** y segmentación mediante **Clustering** (K-Means / GMM) para clasificar automáticamente tramos de telemetría en modos operativos reales sin etiquetas previas (_Quali Max Attack_, _Carrera Equilibrado_, _Harvest/Clipping_, _Override Mode_).

### Fase 2: Gemelo Digital / Modelo Subrogado (Supervisado / Series Temporales)

- **Objetivo:** Construir un simulador rápido capaz de predecir el tiempo por micro-sector, la ganancia de velocidad y el consumo energético estimado dado un nivel de despliegue eléctrico y las condiciones del circuito.
- **Modelado (Módulos 3.5, 3.7, 3.11, 3.14):**
  - _Enfoque Tabular:_ `Pipeline` de Scikit-Learn con `RobustScaler`, selección de variables y regresores de ensamblado (**XGBoost / LightGBM / Random Forest**) validados con `GroupKFold` (agrupando por piloto o carrera para evitar _data leakage_).
  - _Enfoque Secuencial (opcional/complementario):_ Red neuronal recurrente (**LSTM / GRU**) o MLP para modelar la evolución continua de velocidad y estado de carga (SoC) a lo largo de la vuelta.

### Fase 3: Optimización del Mapa Motor y Tabla ECU (Reinforcement Learning)

- **Objetivo:** Replicar cómo los equipos generan mapas óptimos desde cero para un circuito específico (ej. Monza, Spa o Baréin).
- **Entorno (Módulo 3.15):** Entorno personalizado compatible con `gymnasium` que utiliza el Modelo Subrogado de la Fase 2 como motor físico y aplica las restricciones estrictas de la FIA ($4\text{ MJ}$ de batería, $9\text{ MJ}$ de recarga/vuelta, curva de _derating_).
- **Agente:** Entrenamiento de un agente de **Reinforcement Learning** (**PPO** o **DQN** con `stable-baselines3`) cuya función de recompensa minimiza el tiempo total por vuelta sin agotar la batería antes de meta.
- **Entregable Final:** Extracción de la política aprendida en formato de **tabla de consulta (_Lookup Table_) 2D/3D** (Velocidad $\times$ Marcha $\times$ SoC $\rightarrow$ kW MGU-K) y mapas 2D del circuito coloreados por intensidad de despliegue/recarga.

---

## 5. Estado Actual y Reglas de Colaboración para las IAs

- **Última actualización:** 19 dic 2026 (16:20) — **Proyecto académico terminado y presentado el 12 dic 2026; mejoras post-presentación activas (portfolio).** Completada e integrada en `src/` la primera gran mejora post-presentación: **control continuo de potencia MGU-K (`Box([-1, 1])`) con `SAC`/`TD3`/`PPO` + frenada regenerativa proporcional (*trail braking*)** (`src/config.py`, `src/utils/rl_env.py`, `src/main.py`, verificada **`10/10 PASS`**), junto a la publicación y documentación en `README.md` del enlace público de descarga de `circuits_2026_all.parquet` (23 GP completos sin necesidad de F1TV), docstrings PEP 257/Google (`20/20` en `src/`, `85` en notebooks), archivado de `part 1..4.ipynb` en `src/notebooks/archive/` y validación física del Paso 9 en `experiment_continuous_rl.ipynb` (7 circuitos validados, `0` dep, `corr_v = 0.981–0.991` / `corr_p = 0.916–0.933`).
- **Estado actual del repositorio (`BorjaBG/F1-2026-power-unit-ml`):**
  - **Infraestructura y seguridad:** Kernel Anaconda `base` (Python 3.13.9) con `fastf1` 3.9.2, `matplotlib` 3.10.0, `xgboost`, `lightgbm`, `gymnasium`, `stable-baselines3` y `python-dotenv`. Credenciales de F1TV Access configuradas en `.env` (ignorado en Git) y documentadas en `.env.example`. `.gitignore` actualizado para excluir `data/`, `.env`, tokens y `.vscode/`.
  - **Circuito banco de pruebas inicial:** **Monza 2026 (Italian Grand Prix, Ronda 13)**; ampliado posteriormente a **10 circuitos 100 % en seco + Losail (R22)** para generalización universal.
  - **Notebook consolidado `final.ipynb` (07 dic 2026, eje único de trabajo):** unifica de principio a fin el pipeline multi-circuito que antes estaba disperso en 4 notebooks: setup (.env + caché FastF1) → auditoría meteo 2026 → extracción de micro-sectores 50 m por circuito → EDA → Fase 1 (PCA 6 PCs + KMeans k=6, fit solo en Train) → Fase 2 (surrogate LightGBM + LOCO CV + experimento Q+R vs Solo-R + PIML oficial + zero-shot Losail) → Fase 3 (PPO en 1 vuelta con ECU LUT 2D; `MultiLapCircuit2026Env` de 50 vueltas con PIML conectado, ruido estocástico 200 sims IC 95 %, validación vs tiempos reales 2026) → mapas de calor kW sobre (X, Y) por segmentos con leyenda única → resumen final. Ejecutado completo con `nbconvert --execute`: **17/17 celdas de código, 0 errores**. `notebook.ipynb`, `part 2.ipynb`, `part 3.ipynb` y `part 4.ipynb` quedan como histórico/PoC; `final.ipynb` es el que se usa de verdad. Artefactos en `models/`: `lgbm_surrogate_monza2026.joblib`, `lgbm_surrogate_circuit_agnostic.joblib`, **`lgbm_surrogate_piml.joblib`** (nuevo, modelo oficial) y `ppo_monza2026.zip`. Pendiente de commit junto con `models/`.
  - **Notebook de predicción por circuito `predict_circuit.ipynb` (08 dic 2026) + corrida completa de la temporada:** selector interactivo (`ROUND_TO_PREDICT = int(input("Elige el circuito que quieres simular (1-24): "))`, verificado por stdin; en ejecuciones automatizadas se parchea la línea en una copia), catálogo `CIRCUITS_2026` de las 22 rondas con su rol (7 train / 3 test / 4 lluvia / 10 nuevo / 1 zero-shot Losail) y límites FIA por circuito. Almacenamiento unificado en `data/processed/circuits_2026_all.parquet` (520 715 tramos, 22 rondas; migración automática de `round_*.parquet` + alta incremental). Ejecutado las 22 rondas con PPO 120 000 pasos: **22/22 OK**, informe en `reports/informe_circuitos_2026.md` (tabla global + figura resumen `reports/img/overview.png` + sección por circuito con sus 3 gráficas `reports/img/round_XX_panels.png`), métricas `reports/metrics/round_XX.json` y notebooks ejecutados `reports/exec/predict_rXX.ipynb`.
  - **Fase 1 — COMPLETADA (`notebook.ipynb`):**
    - Descargadas y cacheadas las sesiones de **Carrera (`R`)** (889 vueltas limpias de 1054, 21 pilotos) y **Clasificación (`Q`)** (97 vueltas lanzadas limpias de 307 con `pick_quicklaps()`), sumando **986 vueltas limpias**.
    - Validación física inicial sobre la vuelta rápida de `ANT` (624 muestras): suavizado `a_x_smooth`, curva MGU-K FIA 2026 (`mguk_limit_kw`) y detección de _derating_ (> 290 km/h) y _super-clipping_.
    - Segmentación en micro-sectores de **50 m** (`extract_session_microsectors`), limpieza de 329 bordes (`df_clean`: `113 949` tramos) y depuración post-EDA (`df_model`: `113 488` tramos tras filtrar 4 vueltas lentas `> 91 s` en `R`).
    - Refinamiento físico de indicadores: `real_clipping` (`5 383` tramos: `8.44 %` en `Q` vs `4.34 %` en `R`, _clipping_ a fondo en `Q` frente a _Lift and Coast_ en `R`) y `real_override` (`13 209` tramos: `4.51 %` en `Q` vs `12.42 %` en `R`, _Override_ efectivo en recta `> 290 km/h` a fondo).
    - **Reducción de dimensionalidad (`StandardScaler` + `PCA` sobre 10 variables no redundantes):** Con **6 componentes** se retiene el **95.4 %** de la varianza (`PC1`: recta/derating vs curva `41.2 %`; `PC2`: aceleración vs frenada `23.5 %`; `PC3`: `real_clipping` `9.4 %`; `PC4`: `real_override` `8.7 %`).
    - **Clustering y comparativa (`KMeans` vs `GMM`):** Búsqueda `k = 2..8` (Codo + Silhouette) con máximo claro en **`k = 6`** (`Silhouette = 0.4909` en K-Means frente a `0.3844` en GMM; `ARI = 0.6915`, `99.0 %` de tramos con confianza $\ge 95 \%$ en GMM). Los 6 modos descubiertos corresponden a: `0` Despliegue Pleno `<290` (`41.81 %`), `1` Frenada / Harvest (`9.93 %`), `2` Modo Override en Carrera (`10.28 %`, `96.4 %` en `R`), `3` Recta Derating Estándar (`26.53 %`), `4` Super-clipping Real (`4.74 %`) y `5` Curva Lenta / Chicane (`6.70 %`).
    - **Artefacto generado:** `data/processed/monza_2026_microsectors_clustered.parquet` (`113 488` filas, `25` columnas, incluyendo `real_clipping`, `real_override`, `cluster` y `cluster_name`).
  - **Fase 2 — COMPLETADA (`part 2.ipynb`):**
    - **Prevención empírica de *data leakage*:** Demostrado visual y estadísticamente que `speed_mean` reconstruye `sector_time_s` ($50 / v$, $r = 0.903$). Se reemplazaron las variables instantáneas por el estado de entrada desde el micro-sector anterior (`prev_speed`, `prev_gear`, `prev_mguk_limit` vía `shift(1)` intra-vuelta), resultando en **`112 506` tramos y `22` pilotos**.
    - **Validación anti-*leakage* por Piloto:** `GroupShuffleSplit` 80/20 por `Driver` (`Train`: `88 428` tramos, 17 pilotos; `Test`: `24 078` tramos, **5 pilotos jamás vistos:** `ALB`, `ALO`, `HAM`, `NOR`, `PER` de 5 equipos distintos) y `GroupKFold(5)` por `Driver` dentro de `Train` usando `Pipeline` (`RobustScaler` + `OneHotEncoder`).
    - **Benchmark de 7 modelos (CV 5-fold en Train):** `LightGBM` (`RMSE = 0.1289 s`, `R² = 0.8195`, `0.37 s` fit), `HistGradientBoosting` (`0.1290 s`), `XGBoost` (`0.1291 s`), `Random Forest` (`0.1299 s`), `MLPRegressor` (`0.1306 s`), `Ridge` (`0.1339 s`) y `DummyRegressor` (`0.3034 s`).
    - **Hiperparametrización (`RandomizedSearchCV`, 40 candidatos / 200 fits sobre `LightGBM`):** Mejor `RMSE_CV = 0.1281 s` (`learning_rate=0.01`, `n_estimators=700`, `num_leaves=127`, `max_depth=16`, `min_child_samples=10`, `reg_lambda=5.0`, `subsample=0.85`, `subsample_freq=1`).
    - **Evaluación final en Test (modelo 100 % a priori con `prev_mguk_limit`):**
      - Micro-sector (50 m): **`RMSE = 0.1288 s`**, **`MAE = 0.0882 s`**, **`R² = 0.8207`** (cero *overfitting* respecto a CV; residuos centrados en `0.00 s`).
      - Vuelta completa reconstruida (210 vueltas de 5 pilotos no vistos): **`MAE = 0.514 s`** (~0.6 % de una vuelta de 86 s), **`RMSE = 0.655 s`**, **`R² = 0.8305`**.
    - **Interpretabilidad (`permutation_importance` en Test):** `#1 prev_speed (+0.2352 s)`, **`#2 cluster — modo PU de Fase 1 (+0.0800 s)`**, `#3 throttle_mean (+0.0581 s)`, `#4 micro_sector (+0.0387 s)`, `#5 prev_gear (+0.0269 s)`, `#6 prev_mguk_limit (+0.0254 s)`.
    - **Simulación *What-If* (impacto estático en Carrera sobre los 5 pilotos de Test):** Evitar *Super-clipping* (`4 -> 3`) estima `-0.011 s / vuelta` (`-0.559 s` en 53 vueltas); activar *Override* (`3 -> 2`) estima `-0.029 s / vuelta` (`-1.551 s` en 53 vueltas) — estimaciones observacionales sensibles a confusores (rebufo) y sin propagación secuencial de `prev_speed`.
    - **Artefacto guardado:** `models/lgbm_surrogate_monza2026.joblib`.
  - **Fase 3 — COMPLETADA (`part 3.ipynb`):**
    - **Entorno `Monza2026Env(gym.Env)`:** Episodio de `119` micro-sectores (`0..118`, descartando `119–120` por deriva GPS) en aire limpio (sin `Override`), precomputando la rejilla del gemelo digital `LightGBM` (`12 095` estados) para simulación rápida, acoplado a física longitudinal ($\Delta a = \Delta P / (m \cdot v)$, $m = 798\text{ kg}$) y reglas estrictas FIA 2026 (batería `0..4 MJ`, recuperación máx. `9 MJ / vuelta`, curva de *derating* 290–345 km/h y sostenibilidad `SoC_final >= 2.0 MJ`). Espacio de acciones discreto `Discrete(3)` (`0`: Ahorro/Clip, `1`: Equilibrado 50 %, `2`: Ataque 100 %).
    - **Benchmark (5 baselines + 3 algoritmos RL × 3 semillas `[42, 123, 7]`, `50 000` pasos c/u):**
      - Baselines: Siempre Ahorro (`91.371 s`, `4.0 MJ`), Siempre Ataque (`91.192 s`, `73` tramos sin batería, `-102.03`), Aleatoria (`92.231 s`), Heurística `<270` (`88.563 s`, pero insostenible `SoC = 0.80 MJ`, recompensa `-91.56`).
      - **`PPO` (Ganador absoluto):** Recompensa **`-88.926 ± 0.032`**, mejor vuelta **`88.890 s`** (`-2.48 s/vuelta` vs Siempre Ahorro), `SoC` final medio **`2.247 MJ`** (100 % sostenible), **`8.833 MJ`** recuperados (**98.1 %** del límite FIA de 9 MJ) y **`0.0`** tramos sin batería.
      - `A2C`: `-94.486 ± 5.005` (`13.7` tramos sin batería). `DQN`: `-94.811 ± 1.355` (insostenible `0.63 MJ`).
    - **Entregables extraídos:** Política óptima *bang-bang* (`0` vs `2`) con 4 ciclos de carga/descarga por vuelta, **ECU Lookup Table 2D** (`Velocidad × SoC`) con frontera diagonal limpia (ataque hasta 220 km/h con `0.2 MJ` $\rightarrow$ hasta 310 km/h con `3.8 MJ`), y validación espacial frente a la vuelta rápida real de **`ANT` (Lap 53, `83.504 s`)**: **`90.9 %` de coincidencia en frenadas/*clipping*** (`20/22` tramos) y **`69.2 %` en salidas de curva `<290 km/h`** (`27/39` tramos).
    - **Artefacto guardado:** `models/ppo_monza2026.zip`.
  - **Fase 4 — Generalización Multi-Circuito *Circuit-Agnostic* COMPLETADA (desarrollada en `part 4.ipynb`, consolidada en `final.ipynb`):**
    - **Auditoría meteorológica y normativa FIA 2026:** Verificadas `21` rondas de 2026 (`Rainfall == False` en 17 carreras; excluidas lluvia en Miami R4, Países Bajos R12, Baréin R16 y Brasil R20). Incorporados límites oficiales FIA 2026 *Power Unit Information* (Art. C5.2.10: `8.5 MJ` en carrera en Mónaco/Hungría/Singapur/Bakú/Spa, reducidos a `7.0 MJ` en Monza Carrera y `5.0 MJ` en Monza `Q` para evitar *super-clipping* extremo; Art. C5.2.8iii zonas urbanas capadas).
    - **Cómo se resolvió la generalización sin `micro_sector`:** Extracción reanudable por circuito (`data/processed/circuits/round_XX.parquet`) sobre **10 circuitos 100 % en seco** (`235 518` tramos, `Q` completo + muestra equilibrada de `150` vueltas limpias en `R` con compuestos `SOFT`/`MEDIUM`/`HARD`). Se sustituyó `micro_sector` por **geometría universal calculada desde `(X, Y, Z)`** (`compute_track_geometry`: `curvature`, `curvature_ahead` a +150 m, `slope` y `rel_dist`).
    - **Split estratificado por categoría de velocidad (7 Train / 3 Test jamás vistos):**
      - *Train (7):* `R13` Monza, `R10` Spa (Alta) · `R7` Barcelona, `R3` Suzuka, `R5` Canadá (Media) · `R11` Hungría, `R17` Singapur (Baja).
      - *Test unseen (3):* `R15` **Bakú** (Alta) · `R9` **Silverstone** (Media) · `R6` **Mónaco** (Baja).
    - **Fase 1 Global sin *leakage* (`fit` solo en 7 Train):** `6 PCs` (`94.8 %` varianza) + `KMeans(k=6)` con `Silhouette = 0.4681` en Train y **`0.4793` en los 3 circuitos Test**.
    - **Fase 2 Universal — Evolución a *Physics-Informed ML* (`surrogate_piml`):**
      - *Versión inicial directa (`LightGBM`):* CV *Leave-One-Circuit-Out* (`GroupKFold(7)`) `RMSE = 0.1747 ± 0.0223 s`, `R² = 0.7417`; Test global `R² = 0.7530`, `RMSE = 0.2099 s` (Silverstone `1.06 %`, Mónaco `2.75 % / R² 0.508`, Bakú `3.68 %`).
      - *Experimento `Q+R` vs `Solo-R` (evaluado estrictamente en vueltas de Carrera `R` del Test):* **`Q+R` ganó** (`RMSE = 0.1675 s`, `R² = 0.8210`) frente a `Solo-R` (`RMSE = 0.1728 s`, `R² = 0.8095`), confirmando que incluir `Q` aporta variedad de alta velocidad/clipping sin perjudicar carrera.
      - *Versión mejorada **Physics-Informed ML (`surrogate_piml`)**:* En lugar de predecir `sector_time_s` desde cero (donde los árboles sufren extrapolando la hipérbola $50/v$ a curvas de 50 km/h), se predice el **residuo físico** $\Delta t = t_{\text{real}} - t_{\text{kin}}$ con $t_{\text{kin}} = 50 / \max(v_{\text{prev}}/3.6, 10)$, añadiendo `prev_ax` (aceleración previa intra-vuelta, cero leakage), eliminando `fia_harvest_limit_mj` como feature (evitando atajos de circuito) y regularizando `LightGBM` (`num_leaves=63, max_depth=10, min_child_samples=50, colsample_bytree=0.8, reg_lambda=10.0`). **Salto en Test (3 circuitos jamás vistos):** `R²` global `0.7530` $\rightarrow$ **`0.7905`**, `RMSE` `0.2099` $\rightarrow$ **`0.1933 s`**, `MAE` vuelta **Silverstone `0.511 s` (`0.55 %`, `R² 0.814`)**, **Mónaco `1.500 s` (`2.03 %`, `R² 0.603`)**, **Bakú `2.609 s` (`2.47 %`, `R² 0.854`)**.
    - **Fase 3 Multi-Circuito — Carrera Completa de 50 Vueltas (`MultiLapCircuit2026Env` + `PPO` con gemelo oficial `surrogate_piml`) y validación contra F1 2026 real:**
      - Entorno de carrera sostenible con `SoC` encadenado, peso variable FIA 2026 (**`768 kg + fuel`**, `100 → 0 kg`), *brake-by-wire* (`delta_a = 0.0` en frenada), `prev_ax` realista por sector, *Reward Baseline Subtraction* con constante fija `t_ref[sector]`, penalización `1.00` por tramo agotado, `120_000` pasos PPO, ruido estocástico estilo `F1Strategist` (200 sims, IC 95 %) y límites FIA 2026 por circuito (Eco, Equilibrado y PPO evaluados sobre el mismo simulador PIML):
        - **Bakú (`8.5 MJ / 350 kW`):** `103.30 s/v` (`5164.9 s` vs Eco `5483.4 s` → **`-318.4 s`**, `-6.37 s/v`), `SoC medio / V50 = 3.98 / 4.00 MJ`, **`0` tramos sin batería** (vs `1,337` Equilibrado), `65 % / 1 % / 34 %`.
        - **Silverstone (`7.0 MJ / 350 kW`):** `95.15 s/v` (`4757.7 s` vs Eco `4852.8 s` → **`-95.1 s`**, `-1.90 s/v`), `SoC medio / V50 = 2.23 / 2.49 MJ`, **`0` tramos sin batería** (vs `1,406` Equilibrado), `52 % / 29 % / 20 %`.
        - **Mónaco (`8.5 MJ / 250 kW Rev1`):** `75.59 s/v` (`3779.6 s` vs Eco `4008.5 s` → **`-228.9 s`**, `-4.58 s/v`), `SoC medio / V50 = 2.77 / 2.81 MJ`, **`0` tramos sin batería** (vs `0`), `35 % / 0 % / 65 %`.
      - **Validación contra tiempos reales de la temporada F1 2026 (`test_mc`, modelo oficial PIML):** desviación frente a la mediana real de **`-3.24 %`** en Bakú (`-1.85 %` vs Top 10 %), **`+1.22 %`** en Silverstone (`+3.08 %` vs Top 10 %) y **`-4.63 %`** en Mónaco (`-1.73 %` vs Top 10 %; nota: Mónaco solo dispone de 10 vueltas limpias en `R`).
      - **Validación *zero-shot* en Losail (GP de Catar 2026, Ronda 22, `20 346` tramos):** gemelo directo `MAE = 2.201 s/vuelta` (`2.56 %`, `R² = 0.6234`); **gemelo PIML `MAE = 1.907 s/vuelta` (`2.22 %`, `R² = 0.6842`)**.
  - **Decisiones de alcance definitivas (actualizadas 07 dic 2026):**
    - **Producto principal único = pipeline Multi-Circuito *Circuit-Agnostic* consolidado en `final.ipynb`** (07 dic 2026): es el único notebook que entra en la presentación, en `src/notebooks/` de producción y como eje de `src/memoria.ipynb`.
    - **Monza (`notebook.ipynb`, `part 2.ipynb`, `part 3.ipynb`) y `part 4.ipynb`:** quedan **fuera de la presentación**; se archivan como prototipo inicial (PoC) e iteraciones previas, mencionados brevemente en la memoria como motivación del salto multi-circuito.
    - **Split oficial para `src/data/train.csv` / `test.csv`:** por circuitos (`7` Train / `3` Test jamás vistos: Bakú R15, Silverstone R9, Mónaco R6).
    - **6 clústeres físicos vs 3 acciones de control ECU:** los 6 clústeres de Fase 1 describen estados físicos observados en telemetría (frenada, curva lenta, despliegue pleno, derating obligatorio, super-clipping, override), mientras que las 3 acciones del RL (`0` Ahorro/Clip, `1` Equilibrado 50 %, `2` Ataque 100 %) son las órdenes de control de la ECU en zonas de aceleración (en frenada manda el *brake-by-wire* automático).
    - **Visualización estrella (Bloque A, hecha el 07 dic en `final.ipynb` §6.3):** **mapas de calor de potencia eléctrica (`kW`) sobre el trazado real `(X, Y)`** de Bakú, Silverstone y Mónaco dibujados como **línea del trazado coloreada por segmentos de 50 m** (`LineCollection`, sin puntos) con **una única leyenda (colorbar) compartida**: ataque `+350 kW` en rojo, equilibrado en amarillo, *super-clipping* en naranja, frenada regenerativa `-350 kW` en azul.
  - **Registro de modificaciones e iteraciones de diseño (el "porqué" metodológico):**
    1. **Autenticación y datos 2026 (`notebook.ipynb`):** Se actualizó `fastf1` de `3.8.0` a `3.9.2` con credenciales F1TV Access en `.env` (ignorado en Git) al comprobar que la telemetría de 2026 requiere token de Live Timing.
    2. **Refinamiento de variables físicas (`notebook.ipynb`):** El umbral inicial de *super-clipping* (`a_x <= 0.2`) mezclaba equilibrio aerodinámico de velocidad punta con recarga activa, saliendo más alto en `Q` que en `R`. Se creó `real_clipping` (`a_x < -0.5` con gas `>= 99 %` y `> 290 km/h`) y se separó del *Lift and Coast* de carrera. Análogamente, `override_pct` tenía correlación `~0` porque el tráfico `< 1 s` ocurría igual en curvas lentas (`25.96 %`) que en rectas (`29.93 %`); se refinó a `real_override` (`> 290 km/h` a fondo), logrando que el PCA concentrase mejor la señal (`64.7 %` en PC1+PC2) y `KMeans(k=6)` pasase a `Silhouette = 0.4909`.
    3. **Blindaje total contra *data leakage* (`part 2.ipynb`):** Se demostró empíricamente ($50/v$, $r=0.903$) por qué `speed_mean` no podía entrar como feature, y al detectar en `permutation_importance` que `mguk_limit_mean` filtraba velocidad del propio tramo (`+0.0857 s`), se sustituyó por `prev_mguk_limit` (`shift(1)` intra-vuelta), subiendo `cluster` al #2 de importancia (`+0.0800 s`) sin perder precisión (`RMSE = 0.1288 s`). Se eligió agrupar por `Driver` (pilotos completos fuera en Test) para probar física generalizable de motorista PU en lugar de memorizar un piloto.
    4. **Rediseño del entorno RL (`part 3.ipynb`):** Inicialmente se propuso usar los 6 clústeres como acciones (`Discrete(6)`) con máscara por sector, pero al comprobar que en aire limpio muchas rectas solo tenían un modo factible (ej. sector 70), se pasó a `Discrete(3)` (*Ahorro/Clip*, *Equilibrado*, *Ataque*) acoplado al `t_base` del gemelo digital mediante física longitudinal ($\Delta a = \Delta P / (m \cdot v)$) y precomputación vectorizada en rejilla (`~2 000x` más rápido).
    5. **Salto a multi-circuito *circuit-agnostic* y geometría `(X, Y, Z)` (`part 4.ipynb`):** En Fases 1–3, el índice `micro_sector` (`0..118`) estaba atado al trazado de Monza (el tramo 19 es la *Prima Variante* en Monza, pero en Spa o Mónaco es otro punto distinto), por lo que un modelo entrenado con `micro_sector` no puede predecir circuitos nuevos. Para hacerlo **agnóstico al circuito (*circuit-agnostic*)**, se eliminó `micro_sector` y el nombre del circuito de las features y se sustituyeron por **geometría física universal** calculada a partir de las coordenadas GPS `(X, Y, Z)` de `fastf1` (en décimas de metro $\rightarrow$ metros):
       - `curvature`: curvatura local del plano $(X, Y)$ mediante $\frac{|x'y'' - y'x''|}{(x'^2 + y'^2)^{3/2}}$ (`0` en recta, alta en chicanes/horquillas).
       - `curvature_ahead`: curvatura media de los siguientes 3 tramos (~150 m por delante) para anticipar la llegada a curvas y zonas de frenada.
       - `slope`: pendiente longitudinal $\Delta Z / \Delta s$ (subidas y bajadas, clave en Spa o Austin).
       - `rel_dist`: posición normalizada en la vuelta (`0..1`).
       Además, se descartaron carreras con lluvia (`Rainfall == True` en R4, R12, R16, R20), se añadió Canadá (`R5`) a Train para cubrir frenadas *stop-and-go* (7 Train / 3 Test estratificados por velocidad) y se ajustó `build_circuit_env` con *fallback* a `Q+R` (`len < 500`, `n >= 3`) para circuitos con pocas vueltas limpias en carrera como Mónaco.
    6. **Salto de 1 vuelta a carrera completa de 50 vueltas y caza de bugs de RL/física (`part 4.ipynb`, 06 dic 2026):** Al pasar a episodios multi-vuelta se detectaron y resolvieron tres problemas reales de ingeniería: (a) **colapso de política** por baja relación señal-ruido (`-t_step` variaba `±2 s` por geometría frente a `±0.025 s` de la acción), resuelto mediante *Reward Baseline Subtraction* con referencia constante `t_ref[sector]` (evitando además *reward hacking* sobre `t_base(v)`); (b) **bug físico de *brake-by-wire*** (aplicar `delta_a` en frenada creaba frenada fantasma si `SoC < 4.0 MJ`, haciendo a `Eco` artificialmente más rápido que `Ataque`), resuelto fijando `delta_a = 0.0` en `is_braking`; y (c) incorporación de **límites FIA 2026 por circuito** (`Bakú 8.5 MJ/350 kW`, `Silverstone 7.0 MJ/350 kW`, `Mónaco 8.5 MJ/250 kW Rev1`) y masa real 2026 (`768 kg + fuel`).
    7. **Gemelo Digital *Physics-Informed ML* (`part 4.ipynb`, 06 dic 2026):** Para minimizar el error en circuitos jamás vistos (especialmente curvas de 50 km/h en Mónaco y recta de 2,2 km en Bakú), se reformuló el target al residuo físico `sector_time_s - 50/v_prev` con `prev_ax` y regularización LOCO, reduciendo el error de vuelta a `0.55 %` en Silverstone, `2.03 %` en Mónaco y `2.47 %` en Bakú (`R²` global `0.7905`).
    8. **Revisión completa de `BorjaBG/F1Strategist` (07 dic 2026):** leído el repo entero en GitHub (`src/etl.py`, `physics_engine.py`, `risk_estimator.py`, `montecarlo.py`, `main.py`, `config.py`, README bilingüe, `.gitignore` con excepciones de CSV, `requirements.txt`, 2 CSV procesados commiteados). **Ya adoptado previamente** (ver §8): masa variable `768 kg + fuel` y ruido estocástico (σ=0.3 s + 3 % error grave + 1 % vuelta rápida, 200 sims IC 95 %) en `MultiLapCircuit2026Env`. **Patrones identificados para el Bloque B/C**: estructura `src/` + `config.py` + `main.py` CLI + `requirements.txt` + `.gitignore` con `!src/data/*.csv` + README bilingüe con tabla de validación. **Pendientes para memoria §VI**: filtro de vueltas limpias Theil-Sen + rolling-median + IQR (`calculate_clean_baseline_pace`), detección SC/VSC/red flag por mediana de campo (`detect_sc_vsc_and_pit_laps`), matriz de riesgo P(SC|circuito, ventana 5 vueltas) (`risk_estimator.py`) para inyectar SC/VSC en el entorno RL, y Monte Carlo bifásico (cribado 2 sims → top 50 → 200 sims) para evaluar políticas con IC. **Descartado**: todo el motor de neumáticos (MTD, C1–C5, wear por Newton, `translator_model`) — fuera de alcance de la unidad de potencia 2026.
    9. **Consolidación en `final.ipynb` (07 dic 2026):** el usuario creó `final.ipynb` para tener en un único notebook todo lo que se utiliza de principio a fin (los 4 notebooks anteriores tenían código usado y código descartado mezclado). Se volcó el pipeline multi-circuito completo de `part 4.ipynb` más el setup de `notebook.ipynb`, reordenado (datos → EDA → Fase 1 → Fase 2 → Fase 3 → mapas → resumen), con ediciones mínimas: `build_multilap_env` acepta `piml_model` (rejilla PIML = residuo sobre `t_kin_prev`) y registra `p_kw`/`sector_idx` en el `info` para los mapas; la validación vs real usa `ppo_avg` calculado en vez de hardcodeado; zero-shot Losail incluye la métrica con PIML (2.22 % vs 2.56 % directo).
    10. **Bloque A cerrado (07 dic 2026, `final.ipynb`):** (a) centroides y nombres oficiales de los 6 clústeres multi-circuito (0 Curva lenta/chicane, 1 Despliegue pleno <290, 2 Recta Derating estándar, 3 Override en carrera, 4 Frenada/Harvest, 5 Super-clipping real); (b) gemelo **PIML conectado al entorno PPO de 50 vueltas** (`piml_model=surrogate_piml`): Bakú 5085.0 s, Silverstone 4731.5 s, Mónaco 3704.9 s en 50v, **0 tramos sin batería** y SoC final ≥ 2.14 MJ en los 3; validación vs real con PIML: Silverstone **+0.67 %** vs mediana, Bakú −4.74 %, Mónaco −6.51 % vs mediana (−3.67 % vs top 10 %); (c) **mapas de calor kW sobre (X, Y)** como línea coloreada por segmentos de 50 m con colorbar único.
    11. **Revisión crítica y correcciones de `final.ipynb` (07–08 dic 2026):** (a) **ablación anti-*leakage* §4.2b ejecutada:** `R² = 0.7905` (`RMSE = 0.1933 s`) completo vs `0.7899` (`0.1936 s`) sin `cluster/real_clipping/real_override` (Bakú `2.47 %` vs `2.46 %`, Mónaco `2.02 %` vs `2.37 %`, Silverstone `0.55 %` vs `0.56 %`), demostrando que el gemelo PIML **no depende de fuga de datos** y que el clustering aporta interpretabilidad de modos más que ganancia predictiva directa; (b) `prev_ax` realista por sector en `MultiLapCircuit2026Env` y baselines homogéneos sobre PIML; (c) ajuste de penalización por agotar batería a `0.50` (`0.05 s`), `120_000` pasos PPO, colores invertidos en ECU Lookup Tables (`cmap="RdYlGn"`: `2` Ataque verde, `0` Ahorro rojo) y unificación de §6 en un único entrenamiento oficial con PIML; (d) corrección de layouts con `constrained_layout=True` y eje `cax` dedicado en §6 y §6.2 (evitando que la barra de color tape Mónaco).
    12. **Notebook de predicción `predict_circuit.ipynb` y unificación de `.parquet` (08 dic 2026):** creado `predict_circuit.ipynb` con catálogo de los 22 GP de 2026 (`ROUND_TO_PREDICT` configurable) para evaluar cualquier circuito con `lgbm_surrogate_piml.joblib`, entrenar `PPO` 50v con sus límites FIA y generar las 3 gráficas (ECU LUT, SoC 50v y mapa de calor `kW` sobre `(X, Y)`). Unificado el almacenamiento en un **único archivo** `data/processed/circuits_2026_all.parquet` en `final.ipynb` y `predict_circuit.ipynb` (migra automáticamente `round_*.parquet` existentes y añade rondas nuevas sin contaminar el split 7/3 de `final.ipynb`).
    13. **Selector interactivo y corrida de los 22 GP en `predict_circuit.ipynb` (08 dic 2026, tarde):** `ROUND_TO_PREDICT` pasó a `int(input(...))` (verificado respondiendo por el canal stdin del kernel; en ejecuciones batch se parchea la línea en una copia). Se ejecutó el notebook una vez por cada ronda 1..22 (PPO 120 000 pasos, 50 vueltas, IC 95 %): 22/22 OK, todos los circuitos en `circuits_2026_all.parquet` (520 715 tramos) e informe consolidado en `reports/informe_circuitos_2026.md`. Hallazgos (validación vs `LapTime` oficial; la suma de micro-sectores de 50 m queda ~1 s por debajo del oficial por los huecos en los extremos de la vuelta, así que la referencia "real" es el `LapTime`): desvío medio **−1.73 %** vs mediana oficial (**+0.26 %** vs p10 oficial; Train −2.61 % vs jamás vistos −1.68 %), MAE vuelta medio 1.20 % (peor 2.61 % en Mónaco), PPO gana a Eco en 22/22 (−3.67 s/v medio, ≈ −183 s en 50 v) y 19/22 terminan sostenibles sin agotar batería (excepciones detectadas en auditoría: R09 Silverstone 48 tramos, R19 México 248 tramos, y R17 Singapur SoC 1.92 MJ < 2.0). El informe incluye nota metodológica con esta distinción.
    14. **Auditoría física de vuelta completa, mapa de color y ajuste de penalizaciones (08 dic 2026, tarde-noche):**
        - **Colormap `(X, Y)` mejorado** (`final.ipynb` celda 32 y `predict_circuit.ipynb` celda 10): el nivel neutro `0 kW` pasa de blanco/gris a amarillo pálido (`#ffffbf`) en la escala `#084594 -> #6baed6 -> #ffffbf -> #74c476 -> #005a32` para distinguir claramente frenada, *super-clipping*, neutro/solo ICE y despliegue.
        - **Validación vuelta entera con telemetría real (`predict_circuit.ipynb` celdas 12 y 13):** añadida comparativa de Tráfico 30 % + Modo Override (celda 12, impacto `+0.02/+0.03 s/v`) y gráfica de vuelta completa (celda 13) comparando **potencia neta aparente** ($P_{\text{aparente}} = m \cdot v \cdot a_x / 1000$) y perfil de velocidad REAL vs PPO + potencia MGU-K aplicada por PPO. Detectado y corregido bug visual en meta: los últimos micro-sectores parciales (`< 50 m`, `t_step < 0.48 s` => `> 375 km/h` imposibles) creaban picos artificiales (`480 km/h`, `+17 000 kW` en Monza); resuelto excluyendo `iloc[:-2]` y `t_step < 0.48` con nota explícita.
        - **Experimento descartado de `ref_deploy_kw` por clúster (`280 km/h`):** se probó bajar `ref_deploy_kw` en rectas (`cluster 2, 3, 5`) y subir el umbral de *super-clipping* de `220` a `280 km/h` para reducir el gap en la recta de Bakú; se descartó y revirtió al comprobar que el techo de velocidad venía del sesgo del gemelo PIML (PPO ya aplicaba `0 kW` en recta) y no de `ref_deploy_kw`.
    15. **Contexto geométrico global (Forma A), PIML 100 % causal y calibración RL `0.35 / 7.0` (08 dic 2026, noche):**
        - **Forma A (*zero-shot* geométrico):** añadidas `circuit_straight_pct` (`(curvature < 0.002).mean()`) y `circuit_curv_mean` (`curvature.mean()`) por trazado en `final.ipynb` (celdas 19, 23, 27) y `predict_circuit.ipynb` (celdas 6, 8) para dar señal global de *drag/downforce* sin datos externos.
        - **Diagnóstico del valle en rectas > 290 km/h y salto a PIML 100 % causal:** al analizar Monza y Bakú en la celda 13 se descubrió que pasar `cluster == 5` (fijo del tramo real > 290 km/h) a `surrogate_piml` cuando la velocidad simulada era ~`270 km/h` generaba combinaciones fuera de distribución (*OOD*) con caídas artificiales de ~`25–30 km/h` en mitad de recta. Apoyándonos en la ablación §4.2b (`R² = 0.7837` sin endógenas vs `0.7839` con endógenas), se eliminaron **`cluster`, `real_clipping` y `real_override`** del gemelo oficial `models/lgbm_surrogate_piml.joblib` (la Fase 1 de clustering se mantiene como descubrimiento e interpretabilidad de los 6 modos físicos). Resultado: **Bakú `1.735 %` (`R² = 0.851`)**, **Silverstone `0.767 %` (`R² = 0.815`)**, **Mónaco `1.921 %`**, **Losail R22 *zero-shot* `1.99 %`**. En `predict_circuit.ipynb` (celda 13, Bakú, curva negra **100 % pura** `50/t_step` junto a curva auxiliar `0.7/0.3`): **`corr_v = 0.989`**, **`corr_p = 0.881`** (antes `0.496`), y desapareció el valle en la recta de 2.2 km (`~315 km/h`).
        - **Calibración RL de penalizaciones (`0.35 / 7.0`):** tras probar `0.50/15.0` (acaparamiento `4.00 MJ`), `0.25/5.0` (`0.00 MJ` en Bakú tras Forma A), `0.30/6.0` (`0.00 MJ`), `0.45/9.0` (`4.00 MJ`), se fijó **`0.35` por tramo agotado y `7.0/MJ` en meta** en ambos notebooks (`final.ipynb` celda 27 y `predict_circuit.ipynb` celda 8). Con el PIML causal + `0.35 / 7.0`, Bakú converge a **`SoC 1.48 / 1.55 MJ`**, **`0` tramos sin batería** (vs `1323` en *Equilibrado*), `5195.3 s` (`-6.87 s/v` vs *Eco*, `-2.67 %` vs mediana real, `-1.27 %` vs Top 10 %), LUT diagonal completo `100–340 km/h`; Mónaco `2.74 / 2.79 MJ` (`0` agotados); Silverstone (`7.0 MJ`) `0.41 / 0.56 MJ` (`22` agotados vs `1384`, `+1.70 %` vs mediana real).
    16. **Corrida completa Run v2 sobre los 22 GP del calendario F1 2026 (08 dic 2026, 23:40):** re-ejecutado `predict_circuit.ipynb` sobre las 22 rondas con el **PIML 100 % causal + Forma A + `0.35 / 7.0`** y consolidado en `reports/informe_circuitos_2026.md` (§1.2 y bloques «Run v2» por circuito, conservando el run anterior para trazabilidad), junto a `reports/img/overview_v2.png`, `round_XX_panels_v2.png`, `round_XX_lap_v2.png`, `reports/metrics_v2/` y `reports/exec/predict_rXX_v2.ipynb`. Mejoras clave verificadas en los 22 GP: **MAE vuelta media `0.99 %`** (baja de `1.20 %`), **correlación pura vuelta entera `corr_v = 0.973` / `corr_p = 0.870`**, ganancia PPO vs Eco en **22/22** (`-3.90 s/v` de media), **20/22 con `0` tramos sin batería** (México R19 baja de `248` a `0`; solo R09 Silverstone `22` y R22 Losail `26`), y **Monza R13** elimina por completo los valles de recta (`MAE 0.55 %`, desvío vs `LapTime` oficial mediana **`+0.22 %`**, `corr_v = 0.988`, `corr_p = 0.912`). Único outlier del calendario: R11 Hungría (`-10.69 %`, `corr_v = 0.820`).
    17. **Bloque B (`src/`) + `README.md` + `src/memoria.ipynb` + `.gitignore` (09 dic 2026):**
        - **`.gitignore` depurado (43 líneas):** eliminadas plantillas irrelevantes, `/data/`, `.work/` y `reports/` ignorados, `!src/data/` y `!src/data/*.csv` rastreados.
        - **Gráfico 3D interactivo de clustering (Plotly):** añadido en `final.ipynb` celda 13 (`PC1 × PC2 × PC4`) separando los 6 modos físicos en 3D.
        - **Estructura oficial `src/` creada y verificada (`ast.parse`):** `src/config.py`, `src/utils/` (`geometry.py`, `surrogate.py`, `rl_env.py`), `src/main.py` (solicita número de circuito por consola o `--round`), `requirements.txt`, `src/data/train.csv` (`173,533` filas, `49.75 MB`) y `src/data/test.csv` (`61,985` filas, `17.91 MB`), `src/model/production/` (`lgbm_surrogate_piml.joblib`, `cluster_pipeline_mc.joblib`), `src/notebooks/` (`final.ipynb` y `predict_circuit.ipynb` con todos los imports unificados en una sola celda) y `resources/img/` (9 gráficas Run v2).
        - **`README.md` y `src/memoria.ipynb`:** redactado `README.md` sobrio sin emojis y creada/ejecutada `src/memoria.ipynb` (6 secciones oficiales, imports agrupados en celda 1, carga en vivo de `train.csv`/`test.csv` y evaluación del modelo de producción).
    18. **Abu Dhabi R23 (temporada completa 23 GP), presentación web interactiva y GitHub Pages (10–11 dic 2026):**
        - **Abu Dhabi R23 incorporado:** añadido al catálogo `src/config.py` (`1-23`), corregido `prepare_piml_features` en `src/utils/surrogate.py` (para columnas `prev_*` con `NaN` al añadir rondas nuevas), extraídos `25,053` tramos a `circuits_2026_all.parquet` (`545,768` totales), evaluado PIML (`MAE 1.59 %`, `R² 0.7896`) y entrenado PPO 120k pasos: **`90.41 s/v` vs `90.27 s` real (`+0.16 %`)**, `−3.35 s/v` vs Eco, **`0` tramos sin batería** (vs `1,263` en *Equilibrado*) y **`corr_v = 0.975` / `corr_p = 0.920`** sin suavizar.
        - **Presentación web `presentacion/index.html` (12 diapositivas):** estilo F1 2026 Pit Wall dark, barra superior `BATERÍA`, animación SVG realista del monoplaza F1 2026 con motor V6 sincronizado (`1-4-2-5-3-6`) y ciclo de 4 fases (`Despliegue +750 kW` → `Solo ICE / Derating` → `Super-clipping −120 kW` → `Frenada −350 kW` cada `6.5 s`), gráfico 3D Plotly offline (`presentacion/img/pca_3d_dark.html`), gráficas dark independientes (`overview_mae_dark.png`, `abudhabi_lut_dark.png`, `abudhabi_map_dark.png` rotado horizontal, `abudhabi_lap_dark.png` sin suavizar) con lightbox zoom al clic, y notebook `presentacion/generar_graficos_presentacion.ipynb`.
        - **GitHub Pages:** creado `.github/workflows/pages.yml` desplegando directamente `./presentacion` mediante GitHub Actions (`https://borjabg.github.io/F1-2026-power-unit-ml/`, enlazado en `README.md`).
    19. **Hito de cierre — Defensa realizada y proyecto académico terminado (12 dic 2026):**
        - **Proyecto académico «terminado» y defendido ante tribunal** (20 min, sin objeciones técnicas). Todo lo registrado del punto **20 en adelante** corresponde a **mejoras post-presentación** para evolucionar el repositorio como proyecto de portfolio (no a cambios exigidos por la entrega del bootcamp).
        - **Batería de pruebas sobre `src/` (13/13 PASS):** verificadas todas las funciones de `config.py`, `utils/geometry.py`, `utils/surrogate.py`, `utils/rl_env.py` (`gymnasium.utils.env_checker.check_env` superado), `main.py` (ejecución completa 120k pasos en Bakú R15, invocación directa en Mónaco R06 250 kW, modo interactivo stdin en Abu Dhabi R23) y `cluster_pipeline_mc.joblib`.
    20. **[Mejora post-presentación] Correcciones post-verificación y Fase 1 experimental de control continuo de potencia (`SAC`/`TD3`) + frenada proporcional (12–14 dic 2026):**
        - **Correcciones en `src/`:** comentario de `src/config.py` actualizado de `22` a `23` GP; `cluster_pipeline_mc.joblib` reempaquetado de `dict` a `sklearn.pipeline.Pipeline` oficial (predicciones idénticas bit a bit sobre las `61,985` filas de `src/data/test.csv`) y carga adaptada en `src/notebooks/predict_circuit.ipynb`.
        - **Notebook experimental aislado `src/notebooks/experiment_continuous_rl.ipynb` (`23` celdas):** sin tocar todavía `src/`, se evaluó el paso de `Discrete(3)` (`PPO`) a control continuo `Box([-1, 1])` (`PPO`, `SAC`, `TD3`), verificado con `check_env` y equivalencia física exacta (`0.000000 s` de diferencia en 50 vueltas frente a *Eco*, *Equilibrado* y *Ataque*).
        - **Frenada regenerativa proporcional (*trail braking*):** escala la recuperación en frenada por `min(350 * brake_pct, 0.40 * m * v * |a_x| / 1000)` en lugar de `-350 kW` planos, acercando los tiempos a la realidad (`104.472 s/v` en Bakú vs `103.797 s/v` planos) y suavizando `|Δp_kw|` un `~10 %`.
        - **Benchmark multi-circuito (5 circuitos × 60k pasos, `proportional_braking=True`):** `SAC` logró **`0` pasos sin batería en 5/5 circuitos** (Mónaco R06, Silverstone R09, Monza R13, Bakú R15, Qatar R22), mientras `TD3` colapsó en Monza (`4,485` dep, `SoC = 0.00 MJ`). Descartados `SmoothActionWrapper`, `n_steps=3`, `tau=0.01`, `[128, 128]` y `100k + batch_size=512` (peor relación tiempo/rendimiento).
        - **Ajuste A/B de `SAC` (`60k`, `net_arch=[256, 256]`, `gamma=0.995`, `lr: 4e-4 → 5e-5`, `batch_size=256`, `tau=0.005`, `train_freq=2`, `gradient_steps=2`):** probado `use_sde=True`, crítico `[512, 256]`, `gamma=0.997` y `target_entropy="auto"`. Ganador: **`target_entropy="auto"`** (mejora media de **`-0.060 s/v`** en los 5 circuitos frente a `-0.5`, `-0.170 s/v` en Monza, `0` dep en 5/5). Actualizado en el `CFG` del Paso 8 del notebook.
    21. **[Mejora post-presentación] Documentación estándar Python, limpieza de notebooks y organización del repositorio (17 dic 2026):**
        - **Docstrings PEP 257 / Google Python Style Guide en `src/`:** documentadas las `19/19` funciones, métodos y clases (`src/main.py`, `src/utils/geometry.py`, `src/utils/rl_env.py`, `src/utils/surrogate.py`) con `Args:`, `Returns:`, `Raises:` cuando aplica y `Examples:` verificados con `doctest` y `py_compile`.
        - **Notebooks limpios y documentados:** añadidos/actualizados `85` docstrings y eliminados `9` imports duplicados en los 11 notebooks del proyecto (verificados con `ast.parse`, `0` errores y salidas guardadas intactas).
        - **Archivado de iteraciones PoC:** movidos `part 1.ipynb`–`part 4.ipynb` desde la raíz a `src/notebooks/archive/` añadiendo ajuste automático de directorio de trabajo (`ROOT` + `os.chdir(ROOT)`) para que sus rutas relativas sigan funcionando.
        - **Celdas Markdown explicativas:** añadidas `26` celdas en español (`part 2` `+8`, `part 3` `+8`, `part 4` `+9`, `src/notebooks/predict_circuit.ipynb` `+1` para la sección 6) en los puntos donde faltaba contexto.
    22. **[Mejora post-presentación] Validación física Paso 9, `.parquet` público sin F1TV e integración completa de control continuo en `src/` (18–19 dic 2026):**
        - **Paso 9 en `src/notebooks/experiment_continuous_rl.ipynb`:** añadida validación contra telemetría real (desvío vs mediana y `p10`, `corr_v`, `corr_p`, SoC 50v y mapa `(X, Y)` desde caché FastF1). Resultados con `SAC` (`60k`, `target_entropy="auto"`, `prop_brake=True`): **Qatar R22** (`corr_v=0.981`, `corr_p=0.921`, `0` dep), **Barcelona R07** (`-0.15 %` vs mediana real, `corr_v=0.990`, `corr_p=0.933`, `0` dep) y **Austin R18** (`-1.18 %` vs mediana real, `+0.60 %` vs `p10`, `corr_v=0.991`, `corr_p=0.916`, `0` dep).
        - **Dataset 23 GP público en Google Drive (sin F1TV):** verificado acceso HTTP `200 OK` (`~24,2 MB`, `circuits_2026_all.parquet`, 23 rondas / `545,768` tramos), enlazado en `README.md` con descarga por navegador y `curl -L`, y comprobado que `src/main.py` ejecuta R23 Abu Dhabi sin importar `fastf1` ni usar credenciales F1TV.
        - **Fase 2 de control continuo integrada en `src/` y verificada (`10/10 PASS`):**
          - `src/config.py`: `RL_DEFAULT_ALGO = "sac"`, `RL_PROPORTIONAL_BRAKING = True`, `RL_CONTINUOUS_TIMESTEPS = 60_000`, `RL_SAC_DEFAULTS` y `RL_TD3_DEFAULTS`.
          - `src/utils/rl_env.py`: `build_multilap_env(..., action_mode="discrete"|"continuous", proportional_braking=False|True)` y `eval_policy(...)` compatible con `Discrete` y `Box` (devolviendo además `p_kw_steps` y `smoothness_kw`).
          - `src/main.py`: `train_rl_agent(...)`, `plot_full_lap_validation(...)` generalizado, menú interactivo `(PIML + RL)` y flags CLI `--algo {sac,td3,ppo_cont,ppo}`, `--timesteps`, `--flat-braking` y `--no-plot`.
          - Pruebas superadas (`10/10 PASS`): `5/5` unitarias (`20/20` docstrings + `doctest`, `23/23` rondas + `R99`, `check_env` en 3 modos, equivalencia 50v `max_diff = 0.00e+00 s`, física *trail braking*, `ask_round_number`, 4 algoritmos + gráficas en Mónaco `250 kW`) y `5/5` E2E CLI incluyendo **producción real `SAC` 60k en Bakú R15** (`104.50 s/v`, `-6.26 s/v` vs Eco, `0` dep, `|Δp_kw| = 103.7 kW`, reproducción exacta del notebook), `--flat-braking`, `TD3`, `PPO` retrocompatible y menú interactivo `stdin` en Abu Dhabi R23.
  - **Estado final de entregables académicos (cerrados el 12 dic 2026):**
    - **Bloque A (Modelado y validación 23 GP):** ✅ COMPLETADO.
    - **Bloque B (Estructura `src/` + `resources/img/` + `.gitignore` + verificación 13/13):** ✅ COMPLETADO.
    - **Bloque C (`src/memoria.ipynb` + `README.md` + `presentacion/` + GitHub Pages + defensa):** ✅ COMPLETADO.
  - **Pendientes post-entrega (mejoras de portfolio, una a una):**
    - [x] **Fase 2 de control continuo en `src/`:** integrada y verificada (`10/10 PASS`) el 19 dic 2026.
    - [x] Subir `data/processed/circuits_2026_all.parquet` (23 GP completos) a la nube personal y añadir el enlace de descarga en `README.md` (18 dic 2026).
    - [ ] Siguientes mejoras opcionales de portfolio: vueltas oficiales por GP (~305 km), SC/VSC + tráfico/Override en RL, modelo de lluvia (`INTERMEDIATE/WET`) y dashboard interactivo Streamlit.
- **Reglas de interacción:**
  1. **Paso a paso y sin editar sin permiso:** Avanzar de forma incremental y validada; **no escribir ni editar archivos de código directamente salvo que el usuario lo pida explícitamente**.
  1. **Buenas prácticas de Data Science:** Evitar siempre el _data leakage_ (usar `Pipeline` y `GroupKFold` cuando haya datos secuenciales/telemetría por vuelta).
  1. **Explicabilidad:** Traducir siempre las métricas técnicas ($RMSE$, $R^2$, $F1$, Silhouette Score) a implicaciones reales de ingeniería de Fórmula 1.
  1. **Actualización del documento:** Cada vez que se tome una decisión arquitectónica importante, se elija un circuito banco de pruebas o se complete una fase, actualizar la sección 5 de este archivo (incluida la línea "Última actualización").
  1. **Ejecución parcial de notebooks (preferencia del usuario, 07 dic 2026):** al editar `final.ipynb` **no reejecutar el notebook entero**; ejecutar solo las celdas afectadas (y las dependientes) con kernel persistente / ejecución celda a celda, para no relanzar los entrenamientos PPO completos.

---

## 6. Entregables y Evaluación — ENUNCIADO OFICIAL (recibido 26 nov 2026)

> **Enunciado del hito 3.8 recibido el 26 nov 2026** (documento `Proyecto_Machine_Learning.ipynb`). Referencia para todas las decisiones de alcance, formato y calendario desde este momento.

### 6.1 Requisitos del proyecto

- **Tipo:** Proyecto individual de Machine Learning.
- **Datos:** origen en el proyecto de EDA si es pertinente, o nueva fuente (Kaggle, APIs, web scraping). **Volumen mínimo: 1.000 observaciones.** ✅ Cumplido con creces: 235 518 micro-sectores de telemetría real (FastF1 API) sobre 10 circuitos 2026 en seco, más Losail (R22) reservado para validación zero-shot (Monza solo, como caso de estudio: 113 488 tramos).
- **Workflow exigido:** recogida de datos, limpieza, EDA, feature engineering, prueba de varios modelos, evaluación con métrica adecuada, interpretación de modelos con visualizaciones, siguientes pasos.

### 6.2 Fechas

- **Jueves 26 de noviembre de 2026:** presentación del tema a la clase en 1 minuto (datos y variable a predecir ya definidos). ✅ Cubierto: tema (mapas motor F1 2026), datos (113k tramos) y target (`sector_time_s`).
- **Jueves 10 de diciembre de 2026 (margen ampliado del usuario hasta viernes 11 dic 2026):** presentaciones finales del proyecto (10-15 minutos, ajustarse al tiempo).

### 6.3 Evaluación y pesos

| Entregable | Peso |
| --- | --- |
| **Presentación** (10-15 min) | **40 %** |
| **Código** | **60 %**, repartido en: |
| — `.ipynb` de memoria (`src/memoria.ipynb`) | 10 % |
| — Repositorio GitHub funcional con la estructura del enunciado | 40 % |
| — README a la altura (portfolio) | 10 % |

- Repositorio privado admisible solo con datos sensibles o consulta previa a profesores (no aplica: el repo es público).
- **Formato de presentación:** PowerPoint, Prezi o similar; combinable con dashboard (Tableau, Streamlit, Plotly...). **Nada de notebooks ni PDF/HTML.**
- **Guion de la presentación (storytelling técnico):** ¿qué problema resolvemos y es resoluble con ML? → ¿qué solución aporta el modelo? → ¿qué modelos se han probado? → ¿qué variables tienen mayor impacto? → ¿qué resultados y conclusiones? → ¿qué decisiones/acciones permite? → ¿qué consecuencias de negocio tiene? Consejos: hilo narrativo, traducir el negocio a números, datos concretos para el business case, empatía inicial (afición/background), demo grabada por si falla la conexión, anexo con posibles preguntas.

### 6.4 Estructura de repositorio EXIGIDA (pendiente de implementar, se hará AL FINAL)

```
src/
├── data/          # datasets train.csv y test.csv utilizados en el entrenamiento
├── notebooks/     # notebooks de limpieza, procesado, EDA e iteraciones de ML
├── utils/         # módulos y funciones auxiliares del proyecto
├── model/         # modelos entrenados listos para producción; el elegido en model/production/
└── memoria.ipynb  # notebook limpio que resume los pasos y sirve como memoria
resources/         # (si aplica) img/ u otros materiales (tableau/, etc.)
```

- **Decisión del usuario (26 nov 2026, actualizada 04 dic):** la reestructuración del repo actual (plano) a este layout se POSPONE AL FINAL, cuando el código esté cerrado (el código se trabaja con la IA de VS Code). Se usará el patrón `src/` + `config.py` + `main.py` ya probado en F1Strategist (sección 8). **Ojo:** hay que des-ignorar explícitamente `src/data/*.csv` en `.gitignore` para que `train.csv`/`test.csv` queden dentro del repo (el enunciado los exige ahí).

### 6.5 Estructura de la memoria (`memoria.ipynb`)

Punto de partida flexible, pero debe responder como mínimo a:

- **I. Introducción:** contexto del problema, justificación de la necesidad, objetivos y alcance.
- **II. Dataset:** descripción (origen, tamaño, variables) y EDA.
- **III. Preprocesamiento:** calidad de datos, decisiones, imputaciones y transformaciones.
- **IV. Modelado:** entrenamiento (supervisado/no supervisado), evaluación e iteraciones, selección e interpretación del modelo final.
- **V. Predicción y resultados finales:** solución final, impacto en negocio, visualizaciones.
- **VI. Conclusiones y futuros pasos:** fortalezas/debilidades y mejoras propuestas.

### 6.6 Estado de las fases respecto al enunciado (actualizado 11 dic 2026)

- **Bloques A, B y C — 100 % COMPLETADOS Y VALIDADO EN LOS 23 GP (temporada completa):** Clustering global sin leakage (`Silhouette Test = 0.4793`), Gemelo Digital *Physics-Informed ML* **100 % causal + contexto geométrico global (Forma A)** (`R² = 0.7837` en 3 circuitos jamás vistos; **MAE vuelta media `1.02 %` sobre los 23 GP**; ablación §4.2b `0.7837` vs `0.7839`), optimización RL `PPO` en carrera completa de **50 vueltas** con masa variable FIA 2026 (`768 kg + fuel`), *brake-by-wire*, límites FIA por circuito, penalizaciones calibradas (`0.35 / 7.0`) y ruido estocástico (`F1Strategist`), validado en **23/23 GP** (`−3.88 s/v` vs Eco, `21/23` con `0` tramos sin batería, `corr_v = 0.973` / `corr_p = 0.872`; Abu Dhabi R23 `+0.16 %` vs mediana real). Repositorio reestructurado en `src/` (`train.csv`, `test.csv`, `config.py`, `utils/`, `main.py`, `model/production/`, `notebooks/`, `memoria.ipynb` ejecutada), `resources/img/`, `README.md`, `presentacion/` y `.github/workflows/pages.yml`.
- **"Siguientes pasos / futuras mejoras" (sección VI de la memoria):** acciones continuas (`SAC`/`TD3` para control continuo de kW), inyección de riesgo SC/VSC y tráfico, modelado de lluvia (`INTERMEDIATE/WET` + `Rainfall/TrackTemp`), vueltas oficiales por GP (305 km) y filtro de vueltas limpias adaptativo (`Theil-Sen` + `IQR`).
---

## 7. Glosario

- **ICE:** _Internal Combustion Engine_, motor de combustión interna (~400 kW en 2026).
- **MGU-K:** _Motor Generator Unit - Kinetic_, motor eléctrico acoplado al eje que despliega y recupera energía (hasta 350 kW en 2026).
- **MGU-H:** _Motor Generator Unit - Heat_, recuperador de energía del turbo. **Eliminado en el reglamento 2026.**
- **ES:** _Energy Store_, batería. Capacidad útil máxima de $4\text{ MJ}$ por ciclo en 2026.
- **SoC:** _State of Charge_, estado de carga de la batería (energía disponible en un instante dado).
- **Mapa Motor:** estrategia de gestión energética: cuánta energía eléctrica desplegar/recuperar en cada punto de la vuelta.
- **Derating:** recorte reglamentario de la potencia eléctrica máxima en función de la velocidad (curva de la sección 3).
- **Super-clipping:** recuperación de energía en recta levantando parcialmente el acelerador, con el MGU-K actuando como generador.
- **Override:** modo de adelantamiento de 2026 (sustituye al DRS): potencia eléctrica completa mantenida hasta ~337 km/h para el coche que persigue a menos de 1 segundo.

---

## 8. Referencias cruzadas con F1Strategist (revisado completo el 07 dic 2026)

- **Repo hermano:** [BorjaBG/F1Strategist](https://github.com/BorjaBG/F1Strategist) (TFM del Curso de Especialización en IA y Big Data, datos 2024): simulador estocástico de estrategias de neumáticos/paradas con ETL (FastF1 + Theil-Sen + IQR para vueltas limpias), motor físico (regresión lineal asfalto→fuerza en N/vuelta), matriz de riesgo empírica P(SC | circuito, ventana de 5 vueltas) y Monte Carlo bifásico (cribado + 200 sims). Validado en 8 GP de 2024 con error < 2 % en carreras limpias. **Revisado entero el 07 dic 2026** (rama `main`, 11 commits): estructura `src/` con `config.py`, `etl.py` (Theil-Sen, rolling-median, IQR, detección SC/VSC/red flag por mediana de campo), `physics_engine.py` (neumáticos), `risk_estimator.py` (matriz P(SC|circuito, ventana 5, floor 1 %), `montecarlo.py` (ruido gauss σ=0.3 + 3 % U(1.5,3.5) + 1 % U(−1.2,−0.8), MC bifásico 2→top50→200), `main.py` (CLI argparse + menú), `requirements.txt`, `.gitignore` con excepciones de CSV, README bilingüe con tabla de validación y 2 CSV procesados commiteados. **Véase el registro de modificaciones #7 de §5 para qué se adopta, qué queda pendiente y qué se descarta.**
- **Ideas transferibles y decisión de alcance:**

| Idea de F1Strategist | ¿Aplicarla aquí? | Notas |
| --- | --- | --- |
| Masa variable por combustible (`EMPTY_CAR_WEIGHT = 768 kg` FIA 2026, `MAX_FUEL = 110 kg`, ~0.03 s/kg) | **✅ Implementado** | Integrado `m(lap) = 768 + fuel_restante` en `MultiLapCircuit2026Env` (50 vueltas, `100 → 0 kg`) |
| Ruido estocástico de evaluación (gaussiano σ = 0.3 s + cola: 3 % error grave, 1 % vuelta rápida) | **✅ Implementado** | Evaluado sobre las 50 vueltas con 200 simulaciones e intervalos de confianza al 95 % |
| Estructura `src/` + `config.py` + `main.py` CLI | **SÍ, como plantilla** | Es justo el layout que exige el enunciado §6.4 para la reestructuración final |
| Theil-Sen + mediana móvil + IQR para `is_clean` | Futuro (memoria §VI) | Sustituiría el filtro fijo de vueltas lentas (> 91 s) |
| Matriz de riesgo P(SC \| circuito, ventana) | Futuro (memoria §VI) | Inyectar SC/VSC en el entorno RL |
| Monte Carlo bifásico (screen + deep) | Futuro (memoria §VI) | Patrón para evaluar lookup tables con ruido |
| Degradación de neumáticos / estrategia de paradas | Fuera de alcance | No hay datos de wear en telemetría 2026 pública; problema distinto (gomas, no energía) |
