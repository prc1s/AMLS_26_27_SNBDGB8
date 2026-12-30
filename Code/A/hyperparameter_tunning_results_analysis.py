import matplotlib.pyplot as plt
import json, os
from Code.A.config import SUMMARY_FILE_LOC, ANALYSIS_FIGURES_DIR, HYPERPARAMETER_TUNNING_ANALYSIS_FIGURE_LOC


def plot_hyperparameter_tunning_results(results_location):
    # Plot hyperparameter tunning results
    with open(results_location,"r") as f:
        results = json.load(f)

    plt.figure()

    for layer in ["layer1", "layer2", "layer3", "layer4", "fc", "all"]:
        runs = [r for r in results if r["layer"] == layer]
        plt.plot([r["learning_rate"] for r in runs],
                [r["scores"]["f1"] for r in runs],
                marker="o", label=layer)

    plt.xscale("log")
    plt.xlabel("Learning rate")
    plt.ylabel("F1")
    plt.legend()
    os.makedirs(ANALYSIS_FIGURES_DIR, exist_ok=True)
    plt.savefig(HYPERPARAMETER_TUNNING_ANALYSIS_FIGURE_LOC)
    plt.close()

if __name__ == "__main__":
    plot_hyperparameter_tunning_results(SUMMARY_FILE_LOC)