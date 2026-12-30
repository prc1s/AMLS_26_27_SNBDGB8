# global vars
SEED = 42

# Data Ingestion Configuration
DATA_DIR = "Datasets"

# Locations
MODELS_DIR = "Code/B/models"
ANALYSIS_RESULTS_DIR = f"{MODELS_DIR}/analysis"
FIGURES_DIR = "Code/B/figures"

# Different Hyperparameters
MODELS = ["v1", "v2"]
LEARNING_RATES = [1e-2, 1e-3, 1e-4, 1e-5]
DROPOUTS = [0, 0.2, 0.5]
DATA_SIZES = [0.1, 0.25, 0.5, 1.0]

# Best Models
BEST_MODELS = BEST_SETTINGS = {
    "v1": {"learning_rate": 1e-3, "dropout": 0.2},
    "v2": {"learning_rate": 1e-3, "dropout": 0},
}

# Final Hyperparameters
CHOSEN_MODEL = "v1"
FINAL_LEARNING_RATE = 1e-3
FINAL_DROPOUT = 0.2

