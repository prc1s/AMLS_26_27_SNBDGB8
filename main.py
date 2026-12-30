from Code.A.pipeline import main as runA
from Code.B.pipeline import main as runB
import Code.main_config as config
import matplotlib.pylab as plt
from Code.logger import setup_logging
import logging
import os


def main():
    setup_logging("Main Run")
    logger = logging.getLogger(__name__)

    logger.info("-------------INITIATED MODEL A RUN-------------")
    A_results = runA()
    logger.info("-------------COMPLETED MODEL A RUN-------------")

    logger.info("-------------INITIATED MODEL B RUN-------------")
    B_results = runB()
    logger.info("-------------COMPLETED MODEL B RUN-------------")


    plt.figure()
    plt.bar([model for model in ["A", "B"]], [r["f1"] for r in [A_results, B_results]])
    plt.xlabel("Models")
    plt.ylabel("F1")
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    plt.savefig(f"{config.FIGURES_DIR}/{config.A_B_COMPARISON_FILE_NAME}")
    plt.close()
    logger.info(f"Models Comparison figure saved at {config.FIGURES_DIR}/{config.A_B_COMPARISON_FILE_NAME}")

    return None


if __name__ == "__main__":
    main()