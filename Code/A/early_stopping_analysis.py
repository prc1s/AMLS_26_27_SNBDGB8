import json, os
import matplotlib.pyplot as plt
from Code.A.config import DATA_DIR, EARLY_STOPPING_ANALYSIS_OUT_DIR, EARLY_STOPPING_ANALYSIS_FIGURE_LOC, ANALYSIS_FIGURES_DIR
from Code.data_ingestion import DataIngestion
from Code.A.model_trainer import ModelTrainer
import logging


def choose_failure_rate(train, val, layer="fc", lr=1e-3, epochs=50, batch_size=32):
    # Failure rate analysis and plotting
    logger = logging.getLogger(__name__)
    # choose after how many epochs does a model produce worse scores on validation set does it stop
    ModelTrainer(train, val).train_layer(layer=layer, batch_size=batch_size, lr=lr , epochs=epochs, early_stopping=None)
    losses = json.load(open(f"{EARLY_STOPPING_ANALYSIS_OUT_DIR}/{layer}_{lr}_{epochs}_{batch_size}_1.json"))

    fig, ax = plt.subplots()
    ax.plot(range(epochs), losses, label="val loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss")
    ax.legend()
    os.makedirs(ANALYSIS_FIGURES_DIR, exist_ok=True)
    fig.savefig(EARLY_STOPPING_ANALYSIS_FIGURE_LOC)
    logger.info(f"Failure Rate Analysis Plot Saved at {EARLY_STOPPING_ANALYSIS_FIGURE_LOC}")
    plt.close(fig)


if __name__ == "__main__":
    data_ingestion = DataIngestion()
    train, val, test = data_ingestion.ingest_breastmnist(DATA_DIR)
    choose_failure_rate(train,val)