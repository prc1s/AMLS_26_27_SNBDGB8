from Code.logger import setup_logging
import logging, json, os
import Code.B.config as config
from Code.B.trainer import ModelTrainer
from Code.data_ingestion import DataIngestion
from Code.B.data_prep import DataPreperation
from Code.B.hyperparameter_tunning_analysis import plot_hyperparameter_tunning_results

def main(run_hyperparameter_tunning_analysis=False, run_reduced_training_data_analysis=False, run_augmentation_analysis=False):
    setup_logging("Model_B")
    logger = logging.getLogger(__name__)

    # Data Ingestion
    logger.info("---------Initiated Data Ingestion---------")
    data_ingestion = DataIngestion()
    train, val, test = data_ingestion.ingest_breastmnist(config.DATA_DIR)
    logger.info("---------Data Ingestion Completed---------")

    # Test Set
    logger.info("---------Initiated Data Preperation---------")
    test_prep = DataPreperation(test)
    xTest = test_prep.get_x()
    yTest = test_prep.get_y()
    logger.info("---------Data Preperation Completed---------")

    if run_hyperparameter_tunning_analysis:
        logger.info("------Initialising Hyper Parameter Tunning Analysis-----")
        os.makedirs(f"{config.ANALYSIS_RESULTS_DIR}/hyperparameter_tunning_analysis", exist_ok=True)
        for model in config.MODELS:
            summary = []

            for learning_rate in config.LEARNING_RATES:
                for dropout in config.DROPOUTS:
                    trainer = ModelTrainer(model, dropout, train, val)
                    results = trainer.train_model(learning_rate)
                    summary.append({
                        "model":model,
                        "learning_rate":learning_rate,
                        "dropout":dropout,
                        "scores":results
                    })
            with open(f"{config.ANALYSIS_RESULTS_DIR}/hyperparameter_tunning_analysis/{model}_summary.json", "w") as f:
                json.dump(summary, f, indent=2)
        plot_hyperparameter_tunning_results()
        logger.info("------Hyper Parameter Tunning Analysis Completed-----")

    

    return None

if __name__=="__main__":
    main()


