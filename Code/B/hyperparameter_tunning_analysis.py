import json, os
import matplotlib.pyplot as plt
from Code.B.config import MODELS, ANALYSIS_RESULTS_DIR, FIGURES_DIR
import logging

logger = logging.getLogger(__name__)

def plot_hyperparameter_tunning_results():
    # Plots hyperparameter tunning results
    learning_rate_results()
    dropout_results()
    return None


def learning_rate_results():
    for model in MODELS:
        with open(f"{ANALYSIS_RESULTS_DIR}/hyperparameter_tunning_analysis/{model}_summary.json") as f:
            runs = json.load(f)
        lrs = sorted({r["learning_rate"] for r in runs})
        best_f1 = [max(r["scores"]["f1"] for r in runs if r["learning_rate"] == lr) for lr in lrs]
        plt.plot(lrs, best_f1, marker="o", label=model)

    plt.xscale("log")
    plt.xlabel("Learning rate")
    plt.ylabel("Best validation F1")
    plt.legend()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.savefig(f"{FIGURES_DIR}/search_lr_f1.png", dpi=300)
    logger.info(f"Learning-Rate Tunning Plot Saved at: {FIGURES_DIR}/search_lr_f1.png")

def dropout_results():
    plt.figure()
    for model in MODELS:
        with open(f"{ANALYSIS_RESULTS_DIR}/hyperparameter_tunning_analysis/{model}_summary.json") as f:
            runs = [r for r in json.load(f) if r["learning_rate"] == 1e-3]
        plt.plot([r["dropout"] for r in runs], [r["scores"]["f1"] for r in runs], marker="o", label=model)

    plt.xlabel("Dropout")
    plt.ylabel("Validation F1")
    plt.legend()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.savefig(f"{FIGURES_DIR}/search_dropout_f1.png", dpi=300)
    logger.info(f"Dropout Tunning Plot Saved at: {FIGURES_DIR}/search_dropout_f1.png")
