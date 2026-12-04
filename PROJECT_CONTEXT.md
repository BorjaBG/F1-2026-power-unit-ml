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
- **Límites Energéticos de Batería (ES):**
  - Capacidad máxima útil de almacenamiento: $4\text{ MJ}$ por ciclo.
  - Energía máxima recuperable por vuelta: hasta $9\text{ MJ}$ (en circuitos con suficientes zonas de frenada), lo que obliga a múltiples ciclos de carga y descarga dentro de una misma vuelta.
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

- **Última actualización:** 04 dic 2026 — Decisiones de alcance: eje principal = modelo multi-circuito (`part 4.ipynb`), Monza como caso de estudio detallado; split train/test oficial por circuitos (7 train / 3 test); añadida sección 8 de referencias cruzadas con F1Strategist. (Estado anterior: 01 dic 2026) — **Generalización Multi-Circuito *Circuit-Agnostic* COMPLETADA (`part 4.ipynb`):** Auditoría meteorológica (21 rondas, 17 en seco), extracción reanudable de **10 circuitos 100 % en seco** (`235 518` tramos) con geometría universal `(X, Y, Z)` y límites oficiales FIA 2026 por circuito, validación Leave-One-Circuit-Out (`R² = 0.753` global en **Bakú, Silverstone y Mónaco** jamás vistos), generación de *ECU Lookup Tables* 2D con `PPO` en los 3 trazados y validación *zero-shot* en **Losail 2026 (Ronda 22)** (`MAE = 2.201 s/vuelta`, `2.56 %`).
- **Estado actual del repositorio (`BorjaBG/F1-2026-power-unit-ml`):**
  - **Infraestructura y seguridad:** Kernel Anaconda `base` (Python 3.13.9) con `fastf1` 3.9.2, `matplotlib` 3.10.0, `xgboost`, `lightgbm`, `gymnasium`, `stable-baselines3` y `python-dotenv`. Credenciales de F1TV Access configuradas en `.env` (ignorado en Git) y documentadas en `.env.example`. `.gitignore` actualizado para excluir `data/`, `.env`, tokens y `.vscode/`.
  - **Circuito banco de pruebas inicial:** **Monza 2026 (Italian Grand Prix, Ronda 13)**; ampliado posteriormente a **10 circuitos 100 % en seco + Losail (R22)** para generalización universal.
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
  - **Fase 4 — Generalización Multi-Circuito *Circuit-Agnostic* COMPLETADA (`part 4.ipynb`):**
    - **Auditoría meteorológica y normativa FIA 2026:** Verificadas `21` rondas de 2026 (`Rainfall == False` en 17 carreras; excluidas lluvia en Miami R4, Países Bajos R12, Baréin R16 y Brasil R20). Incorporados límites oficiales FIA 2026 *Power Unit Information* (Art. C5.2.10: `8.5 MJ` en carrera en Mónaco/Hungría/Singapur/Bakú/Spa, reducidos a `7.0 MJ` en Monza Carrera y `5.0 MJ` en Monza `Q` para evitar *super-clipping* extremo; Art. C5.2.8iii zonas urbanas capadas).
    - **Cómo se resolvió la generalización sin `micro_sector`:** Extracción reanudable por circuito (`data/processed/circuits/round_XX.parquet`) sobre **10 circuitos 100 % en seco** (`235 518` tramos, `Q` completo + muestra equilibrada de `150` vueltas limpias en `R` con compuestos `SOFT`/`MEDIUM`/`HARD`). Se sustituyó `micro_sector` por **geometría universal calculada desde `(X, Y, Z)`** (`compute_track_geometry`: `curvature`, `curvature_ahead` a +150 m, `slope` y `rel_dist`).
    - **Split estratificado por categoría de velocidad (7 Train / 3 Test jamás vistos):**
      - *Train (7):* `R13` Monza, `R10` Spa (Alta) · `R7` Barcelona, `R3` Suzuka, `R5` Canadá (Media) · `R11` Hungría, `R17` Singapur (Baja).
      - *Test unseen (3):* `R15` **Bakú** (Alta) · `R9` **Silverstone** (Media) · `R6` **Mónaco** (Baja).
    - **Fase 1 Global sin *leakage* (`fit` solo en 7 Train):** `6 PCs` (`94.8 %` varianza) + `KMeans(k=6)` con `Silhouette = 0.4681` en Train y **`0.4793` en los 3 circuitos Test**.
    - **Fase 2 Universal (`LightGBM` *circuit-agnostic*):** CV *Leave-One-Circuit-Out* (`GroupKFold(7)` por `Round`) con `RMSE = 0.1747 ± 0.0223 s`, `R² = 0.7417`. En **Test (3 circuitos jamás vistos)**: **`R² = 0.7530`**, `RMSE = 0.2099 s`, `MAE = 0.1258 s` (Silverstone `R² = 0.788`, `MAE vuelta = 0.978 s / 1.06 %`; Bakú `R² = 0.837`, `3.68 %`; Mónaco `R² = 0.508`, `2.75 %`). Guardado en `models/lgbm_surrogate_circuit_agnostic.joblib`.
    - **Fase 3 Multi-Circuito (`Circuit2026Env` + `PPO`) y validación *zero-shot* en Losail:** Generadas *ECU Lookup Tables* 2D específicas en Bakú (`-3.51 s/vuelta`), Silverstone (`-2.06 s/vuelta`) y Mónaco (`todo en Ataque`). Validado **en *zero-shot* sobre el GP de Catar 2026 (Losail, Ronda 22, `20 346` tramos)** sin reentrenar: **`MAE = 2.201 s/vuelta` (`2.56 %`)** y mapa `PPO` (`-0.46 s/vuelta`, `8.50 MJ` recuperados).
  - **Decisiones de alcance (04 dic 2026):**
    - **Eje narrativo principal = modelo circuit-agnostic** (`part 4.ipynb`); Monza queda como caso de estudio detallado de las Fases 1-3.
    - **Split oficial para `src/data/train.csv` / `test.csv`: por circuitos** (7 train / 3 test: Bakú R15, Silverstone R9, Mónaco R6 fuera). El split por pilotos de Monza (5 pilotos fuera) queda como validación intermedia documentada en la memoria.
    - **Comparativa de tiempos (para memoria/presentación):** vuelta óptima PPO 88.890 s vs vuelta rápida real de carrera ANT Lap 53 = 83.504 s (gap ~5.4 s, explicado por aire limpio, sin degradación de neumático ni caída de combustible, acciones discretas de 3 niveles y restricción conservadora SoC_final >= 2.0 MJ). Precisión del gemelo: MAE 0.514 s/vuelta en 5 pilotos no vistos (Monza) y MAE 2.201 s/vuelta (2.56 %) zero-shot en Losail R22.
    - **Mejoras "más de carrera" propuestas (pendientes de decidir con la IA de VS Code):** stint multi-vuelta con SoC encadenado, masa variable por combustible (ver sección 8, constante de F1Strategist), y gemelo entrenado solo con datos de `R` (experimento: entrenar con todo vs solo-R y comparar RMSE solo sobre vueltas de carrera del test).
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
  - **Próximo paso (Entregables finales para el 10 dic 2026):** Reestructurar el repositorio al layout `src/` exigido en la sección 6.4 (`src/data/train.csv` y `test.csv`, `src/model/production/`, `src/utils/`, `src/notebooks/`, `src/memoria.ipynb`, `resources/img/`), redactar el `README.md` de portfolio y preparar la presentación (PowerPoint/Prezi + dashboard opcional).
- **Reglas de interacción:**
  1. **Paso a paso y sin editar sin permiso:** Avanzar de forma incremental y validada; **no escribir ni editar archivos de código directamente salvo que el usuario lo pida explícitamente**.
  1. **Buenas prácticas de Data Science:** Evitar siempre el _data leakage_ (usar `Pipeline` y `GroupKFold` cuando haya datos secuenciales/telemetría por vuelta).
  1. **Explicabilidad:** Traducir siempre las métricas técnicas ($RMSE$, $R^2$, $F1$, Silhouette Score) a implicaciones reales de ingeniería de Fórmula 1.
  1. **Actualización del documento:** Cada vez que se tome una decisión arquitectónica importante, se elija un circuito banco de pruebas o se complete una fase, actualizar la sección 5 de este archivo (incluida la línea "Última actualización").

---

## 6. Entregables y Evaluación — ENUNCIADO OFICIAL (recibido 26 nov 2026)

> **Enunciado del hito 3.8 recibido el 26 nov 2026** (documento `Proyecto_Machine_Learning.ipynb`). Referencia para todas las decisiones de alcance, formato y calendario desde este momento.

### 6.1 Requisitos del proyecto

- **Tipo:** Proyecto individual de Machine Learning.
- **Datos:** origen en el proyecto de EDA si es pertinente, o nueva fuente (Kaggle, APIs, web scraping). **Volumen mínimo: 1.000 observaciones.** ✅ Cumplido con creces: 235 518 micro-sectores de telemetría real (FastF1 API) sobre 10 circuitos 2026 en seco, más Losail (R22) reservado para validación zero-shot (Monza solo, como caso de estudio: 113 488 tramos).
- **Workflow exigido:** recogida de datos, limpieza, EDA, feature engineering, prueba de varios modelos, evaluación con métrica adecuada, interpretación de modelos con visualizaciones, siguientes pasos.

### 6.2 Fechas

- **Jueves 26 de noviembre de 2026:** presentación del tema a la clase en 1 minuto (datos y variable a predecir ya definidos). ✅ Cubierto: tema (mapas motor F1 2026), datos (113k tramos) y target (`sector_time_s`).
- **Jueves 10 de diciembre de 2026:** presentaciones finales del proyecto (10-15 minutos, ajustarse al tiempo).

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

### 6.6 Estado de las fases respecto al enunciado (actualizado 04 dic 2026)

- **Fases 1, 2, 3 y 4 COMPLETADAS** (ver sección 5). La Fase 2 (gemelo digital supervisado) sigue siendo el núcleo del modelo final; la Fase 3 (RL/PPO + ECU lookup tables) y la Fase 4 (generalización multi-circuito circuit-agnostic + zero-shot en Losail) ya están desarrolladas con rigor, así que entran en la memoria como parte del modelo, no como futuro.
- **"Siguientes pasos / futuras mejoras" (sección VI de la memoria):** stint multi-vuelta con SoC encadenado, masa variable por combustible, gemelo race-only, inyección de riesgo SC/VSC, tráfico, y degradación de neumáticos (ver sección 8).
- El split train/test deberá materializarse en `src/data/train.csv` y `src/data/test.csv` en la reestructuración final, **agrupando por circuito** (3 circuitos test jamás vistos), respetando la lógica anti-leakage.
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

## 8. Referencias cruzadas con F1Strategist (04 dic 2026)

- **Repo hermano:** [BorjaBG/F1Strategist](https://github.com/BorjaBG/F1Strategist) (TFM del Curso de Especialización en IA y Big Data, datos 2024): simulador estocástico de estrategias de neumáticos/paradas con ETL (FastF1 + Theil-Sen + IQR para vueltas limpias), motor físico (regresión lineal asfalto→fuerza en N/vuelta), matriz de riesgo empírica P(SC | circuito, ventana de 5 vueltas) y Monte Carlo bifásico (cribado + 200 sims). Validado en 8 GP de 2024 con error < 2 % en carreras limpias.
- **Ideas transferibles y decisión de alcance:**

| Idea de F1Strategist | ¿Aplicarla aquí? | Notas |
| --- | --- | --- |
| Masa variable por combustible (`EMPTY_CAR_WEIGHT = 798 kg`, `MAX_FUEL = 110 kg`, ~0.03 s/kg) | **SÍ, en alcance** | Meter `m(lap) = 798 + fuel_restante` en la física longitudinal de `Circuit2026Env` |
| Ruido estocástico de evaluación (gaussiano σ = 0.3 s + cola: 3 % error grave, 1 % vuelta rápida) | **SÍ, en alcance** | Evaluar la política PPO con intervalos de confianza en vez de un tiempo puntual |
| Estructura `src/` + `config.py` + `main.py` CLI | **SÍ, como plantilla** | Es justo el layout que exige el enunciado §6.4 para la reestructuración final |
| Theil-Sen + mediana móvil + IQR para `is_clean` | Futuro (memoria §VI) | Sustituiría el filtro fijo de vueltas lentas (> 91 s) |
| Matriz de riesgo P(SC \| circuito, ventana) | Futuro (memoria §VI) | Inyectar SC/VSC en el entorno RL |
| Monte Carlo bifásico (screen + deep) | Futuro (memoria §VI) | Patrón para evaluar lookup tables con ruido |
| Degradación de neumáticos / estrategia de paradas | Fuera de alcance | No hay datos de wear en telemetría 2026 pública; problema distinto (gomas, no energía) |
