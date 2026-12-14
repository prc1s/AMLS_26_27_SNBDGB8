# Configuration file for the project



# Data Ingestion Configuration
DATA_DIR = "Datasets"

# Model Configuration
MODEL_NAME = "resnet50"
WEIGHTS = "IMAGENET1K_V2"

# Train Config
BATCH_SIZE = 16
EPOCHS = 1000
LEARNING_RATE = 1e-3
EARLY_STOPPING = 5
MODEL_OUT_DIR = "Code/A/models"

# Early Stopping Analysis
MODEL_ANALYSIS_OUT_DIR = "Code/A/models/analysis"
EARLY_STOPPING_ANALYSIS_OUT_DIR = "Code/A/models/analysis/early_stopping"
