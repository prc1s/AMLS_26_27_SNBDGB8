import json, os
import matplotlib.pyplot as plt
from Code.A.config import REDUCED_TRAINING_DATA_ANALYSIS_FIGURE_LOC, ANALYSIS_FIGURES_DIR

def plot_reduced_training_data_results(results_location):
    # Plots reduced training data results
    with open(results_location,"r") as f:
            results = json.load(f)
    plt.figure()
    plt.bar([str(r["train_size"]) for r in results], [r["scores"]["f1"] for r in results])
    plt.xlabel("Training size")
    plt.ylabel("F1")
    os.makedirs(ANALYSIS_FIGURES_DIR, exist_ok=True)
    plt.savefig(REDUCED_TRAINING_DATA_ANALYSIS_FIGURE_LOC)
    plt.close()