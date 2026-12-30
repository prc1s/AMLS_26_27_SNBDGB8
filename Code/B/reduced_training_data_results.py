import matplotlib.pyplot as plt
import os,json
from Code.B.config import FIGURES_DIR
def plot_reduced_training_data_results(results_location):
    # Plot reduced training data results
    
    with open(results_location,"r") as f:
            results = json.load(f)
    plt.figure()
    plt.bar([str(r["train_size"]) for r in results], [r["scores"]["f1"] for r in results])
    plt.xlabel("Training size")
    plt.ylabel("F1")
    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.savefig(f"{FIGURES_DIR}/reduced_training_data_results.png")
    plt.close()