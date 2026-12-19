"""Configuración centralizada del proyecto F1-2026-power-unit-ml."""

from pathlib import Path

# Rutas del repositorio
ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
DATA_DIR = ROOT_DIR / "data"
FASTF1_CACHE_DIR = DATA_DIR / "fastf1_cache"
ALL_CIRCUITS_PARQUET = DATA_DIR / "processed" / "circuits_2026_all.parquet"
SRC_DATA_DIR = SRC_DIR / "data"
MODEL_PROD_DIR = SRC_DIR / "model" / "production"
LEGACY_MODELS_DIR = ROOT_DIR / "models"
OUTPUT_IMG_DIR = ROOT_DIR / "resources" / "img"

# Modelos oficiales de producción
PIML_MODEL_NAME = "lgbm_surrogate_piml.joblib"
CLUSTER_MODEL_NAME = "cluster_pipeline_mc.joblib"

# Split oficial Multi-Circuito (10 circuitos 100 % seco: 7 Train / 3 Test jamás vistos)
TRAIN_ROUNDS = [13, 10, 7, 3, 5, 11, 17]  # Monza, Spa, Barcelona, Suzuka, Canadá, Hungría, Singapur
TEST_ROUNDS = [15, 9, 6]                  # Bakú (Alta), Silverstone (Media), Mónaco (Baja)
ZERO_SHOT_ROUND = 22                      # Losail (Catar)

# Parámetros físicos y reglamentarios FIA F1 2026
SEASON_YEAR = 2026
SECTOR_LEN_M = 50
EMPTY_CAR_WEIGHT_KG = 768.0
FUEL_START_KG = 100.0
FUEL_BURN_LAP_KG = 2.0
FUEL_TIME_PENALTY_S_PER_KG = 0.03
SOC_MAX_MJ = 4.0
SOC_INIT_MJ = 2.0
SOC_TARGET_MJ = 2.0
SUPER_CLIPPING_KW = -120.0
SUPER_CLIPPING_SPEED_KMH = 220.0
BRAKE_HARVEST_KW = -350.0

# Hiperparámetros RL calibrados (Run v2 — PIML 100 % causal + Forma A)
RL_DEPLETED_PENALTY = 0.35
RL_FINISH_DEFICIT_PENALTY = 7.0
RL_TRAIN_LAPS = 5
RL_RACE_LAPS = 50
RL_TIMESTEPS = 120_000

# Configuración RL continuo (Box([-1, 1]) + frenada regenerativa proporcional)
RL_DEFAULT_ALGO = "sac"
RL_PROPORTIONAL_BRAKING = True
RL_CONTINUOUS_TIMESTEPS = 60_000
RL_SAC_DEFAULTS = {
    "net_arch": [256, 256],
    "gamma": 0.995,
    "lr_start": 4e-4,
    "lr_end": 5e-5,
    "batch_size": 256,
    "tau": 0.005,
    "learning_starts": 2_000,
    "train_freq": 2,
    "gradient_steps": 2,
    "ent_coef": "auto",
    "target_entropy": "auto",
}
RL_TD3_DEFAULTS = {
    "net_arch": [256, 256],
    "gamma": 0.995,
    "lr_start": 4e-4,
    "lr_end": 5e-5,
    "batch_size": 256,
    "tau": 0.005,
    "learning_starts": 2_000,
    "train_freq": 2,
    "gradient_steps": 2,
    "policy_delay": 2,
    "action_noise_sigma": 0.20,
    "target_policy_noise": 0.15,
}

# Features oficiales del Gemelo Digital PIML 100 % causal (sin cluster/clipping/override)
NUM_COLS_PIML = [
    "prev_speed",
    "prev_gear",
    "prev_mguk_limit",
    "prev_ax",
    "t_kin_prev",
    "curvature",
    "curvature_ahead",
    "slope",
    "rel_dist",
    "throttle_mean",
    "brake_pct",
    "LapNumber",
    "circuit_straight_pct",
    "circuit_curv_mean",
]
CAT_COLS_PIML = ["SessionType", "Compound"]
FEAT_PIML = NUM_COLS_PIML + CAT_COLS_PIML

# Features de la Fase 1 (Clustering PCA + KMeans k=6)
FEATURES_CLUSTER = [
    "speed_mean",
    "ax_mean",
    "throttle_mean",
    "brake_pct",
    "rpm_mean",
    "gear_mean",
    "mguk_limit_mean",
    "derating_pct",
    "real_clipping",
    "real_override",
]

# Catálogo oficial de los 23 Grandes Premios F1 2026:
# round -> (nombre, rol, categoria_velocidad, fia_harvest_limit_r_mj, max_power_kw)
CIRCUITS_2026 = {
    1:  ("Australian Grand Prix",    "Nuevo",      "Media", 8.5, 350.0),
    2:  ("Chinese Grand Prix",       "Nuevo",      "Media", 8.5, 350.0),
    3:  ("Japanese Grand Prix",      "Train",      "Media", 8.5, 350.0),
    4:  ("Miami Grand Prix",         "Lluvia R",   "Media", 8.5, 350.0),
    5:  ("Canadian Grand Prix",      "Train",      "Media", 8.5, 350.0),
    6:  ("Monaco Grand Prix",        "Test",       "Baja",  8.5, 250.0),
    7:  ("Barcelona Grand Prix",     "Train",      "Media", 8.5, 350.0),
    8:  ("Austrian Grand Prix",      "Nuevo",      "Alta",  8.5, 350.0),
    9:  ("British Grand Prix",       "Test",       "Media", 7.0, 350.0),
    10: ("Belgian Grand Prix",       "Train",      "Alta",  8.5, 350.0),
    11: ("Hungarian Grand Prix",     "Train",      "Baja",  8.5, 350.0),
    12: ("Dutch Grand Prix",         "Lluvia R",   "Media", 8.5, 350.0),
    13: ("Italian Grand Prix",       "Train",      "Alta",  7.0, 350.0),
    14: ("Spanish Grand Prix",       "Nuevo",      "Media", 8.5, 350.0),
    15: ("Azerbaijan Grand Prix",    "Test",       "Alta",  8.5, 350.0),
    16: ("Bahrain Grand Prix",       "Lluvia R",   "Media", 8.5, 350.0),
    17: ("Singapore Grand Prix",     "Train",      "Baja",  8.5, 250.0),
    18: ("United States Grand Prix", "Nuevo",      "Media", 8.5, 350.0),
    19: ("Mexico City Grand Prix",   "Nuevo",      "Alta",  8.5, 350.0),
    20: ("São Paulo Grand Prix",     "Lluvia R",   "Media", 8.5, 350.0),
    21: ("Las Vegas Grand Prix",     "Nuevo",      "Alta",  8.5, 350.0),
    22: ("Qatar Grand Prix",         "Zero-shot",  "Media", 8.5, 350.0),
    23: ("Abu Dhabi Grand Prix",     "Nuevo",      "Media", 8.5, 350.0),
}
