# Configuration file for the project



# Data Ingestion Configuration
DATA_DIR = "Datasets"

# Model Configuration
MODEL_NAME = "resnet50"
WEIGHTS = "IMAGENET1K_V2"

# Early Stopping Analysis
ANALYSIS_FIGURES_DIR = "Code/A/figures"
MODEL_ANALYSIS_OUT_DIR = "Code/A/models/analysis"
EARLY_STOPPING_ANALYSIS_OUT_DIR = "Code/A/models/analysis/early_stopping"
EARLY_STOPPING_ANALYSIS_FIGURE_LOC = f"{ANALYSIS_FIGURES_DIR}/epoch_validationLoss.png"

# Hyperparameter Tunning Analysis
SUMMARY_FILE_LOC = "Code/A/models/analysis/hyperparameter_tunning/summary.json"
HYPERPARAMETER_TUNNING_ANALYSIS_FIGURE_LOC = f"{ANALYSIS_FIGURES_DIR}/hyperparameter_tunning_results.png"

# Reduced Training data analysis
REDUCED_TRAINING_DATA_ANALYSIS_SEED = 42
REDUCED_TRAINING_DATA_ANALYSIS_FIGURE_LOC = f"{ANALYSIS_FIGURES_DIR}/reduced_training_data_results.png"

# Final Train Config 
BATCH_SIZE = 32
EPOCHS = 1000
LEARNING_RATE = 1e-3
EARLY_STOPPING = 5
MODEL_OUT_DIR = "Code/A/models"
LAYER = "all"