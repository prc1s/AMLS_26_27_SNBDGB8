from Code.A.config import *
from Code.data_ingestion import DataIngestion
from Code.A.model_trainer import ModelTrainer
from Code.A.early_stopping_analysis import choose_failure_rate
from Code.A.hyperparameter_tunning_results_analysis import plot_hyperparameter_tunning_results
from Code.A.data_prep import DataPreperation
from Code.A.reduced_training_data_results import plot_reduced_training_data_results
from Code.logger import setup_logging
import logging
import os, json

def main(run_early_stopping_analysis=False, run_hyperparameter_tunning_analysis=False, run_reduced_training_data_analysis=False, run_trained_from_random_initialisation_analysis=False, run_augmentation_analysis=False):
    # Runs whole A Code and analysis
    
    setup_logging("Model_A")
    logger = logging.getLogger(__name__)

    # Data Ingestion
    logger.info("---------Initiated Data Ingestion---------")
    data_ingestion = DataIngestion()
    train, val, test = data_ingestion.ingest_breastmnist(DATA_DIR)
    logger.info("---------Data Ingestion Completed---------")

    # Test Set
    logger.info("---------Initiated Data Preperation---------")
    test_prep = DataPreperation(test)
    xTest = test_prep.get_x()
    yTest = test_prep.get_y()
    logger.info("---------Data Preperation Completed---------")

    # Early Stopping Test -> results at Code/A/models/analysis/early_stopping and figure at A/figures/epoch_validationLoss.png
    if run_early_stopping_analysis:
        logger.info("---------Initiated Failure Rate Analysis---------")
        choose_failure_rate(train, val)
        logger.info("---------Failure Rate Analysis Completed---------")

    # hyperparameter tunning on validation set for lr values and layers to see what is best -> Summary results at models/analysis/hyperparameter_tunning/summary.json
    if run_hyperparameter_tunning_analysis:
        logger.info("---------Initiated Hyperparameter Tunning---------")
        summary = []
        for layer in ("layer1","layer2","layer3","layer4", "fc", "all"):
            for lr in (1e-2, 1e-3, 1e-4, 1e-5):
                trainer = ModelTrainer(train, val)
                res = trainer.train_layer(layer, 32, lr, 50, 5)
                summary.append({
                        "layer": layer,
                        "learning_rate": lr,
                        "batch": 32,
                        "scores":res
                })

        os.makedirs(f"{MODEL_OUT_DIR}/analysis/hyperparameter_tunning", exist_ok=True)
        with open(f"{MODEL_OUT_DIR}/analysis/hyperparameter_tunning/summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        # Plotting Hyperparameter Tunning Results -> Figure at Code/A/figures/hyperparameter_tunning_results.png
        plot_hyperparameter_tunning_results(SUMMARY_FILE_LOC)
        logger.info("---------Hyperparameter Tunning Completed---------")

    # Try different train data size to see how it acts -> Results at models/analysis/reduced_training_data/results.json
    if run_reduced_training_data_analysis:
        logger.info("---------Initiated Reduced Training Data Analysis---------")
        reduced_training_data_analysis_results = []
        for train_size in (0.1, 0.25, 0.5, 1.0):
            trainer = ModelTrainer(train, val, train_size=train_size)
            trainer.train_layer(LAYER, BATCH_SIZE, LEARNING_RATE, EPOCHS, EARLY_STOPPING)
            reduced_training_data_analysis_results.append({"train_size": train_size, "scores": trainer.evaluate(xTest, yTest)})
        os.makedirs(f"{MODEL_OUT_DIR}/analysis/reduced_training_data", exist_ok=True)
        with open(f"{MODEL_OUT_DIR}/analysis/reduced_training_data/results.json", "w") as f:
                json.dump(reduced_training_data_analysis_results, f, indent=2)
        
        # Plotting Results -> Figure at Code/A/figures/reduced_training_data_results.png
        plot_reduced_training_data_results(f"{MODEL_OUT_DIR}/analysis/reduced_training_data/results.json")
        logger.info("---------Reduced Training Data Analysis Completed---------")


    if run_augmentation_analysis:
        logger.info("---------Initiated Augmentation Analysis---------")
        trainer = ModelTrainer(train, val, augmentation=True)
        trainer.train_layer(LAYER, BATCH_SIZE, LEARNING_RATE, EPOCHS, EARLY_STOPPING)
        augmentation_analysis_results = trainer.evaluate(xTest, yTest)
        os.makedirs(f"{MODEL_OUT_DIR}/analysis/augmentation_analysis", exist_ok=True)
        with open(f"{MODEL_OUT_DIR}/analysis/augmentation_analysis/results.json", "w") as f:
                json.dump(augmentation_analysis_results, f, indent=2)
        logger.info("---------Augmentation Analysis Completed---------")

    # Final Model Training and Evaluation Against Test Set -> report at models/analysis/final_model_results/results.json
    logger.info("---------Initiated Final Model Training---------")
    trainer = ModelTrainer(train, val)
    trainer.train_layer(LAYER, BATCH_SIZE, LEARNING_RATE, EPOCHS, EARLY_STOPPING)
    final_model_test_results = trainer.evaluate(xTest, yTest)
    os.makedirs(f"{MODEL_OUT_DIR}/analysis/final_model_results", exist_ok=True)
    with open(f"{MODEL_OUT_DIR}/analysis/final_model_results/results.json", "w") as f:
        json.dump(final_model_test_results, f, indent=2)
    logger.info("---------Final Model Training Completed---------")

    
    # Train model with weights randomised to compare pretrained fine tunning to training from scratch -> Results at models/analysis/random_initialisation/results.json
    if run_trained_from_random_initialisation_analysis:
            logger.info("---------Initiated Random Initialisation Analysis---------")
            trainer = ModelTrainer(train, val, pretrained=False)
            trainer.train_layer(LAYER, BATCH_SIZE, LEARNING_RATE, EPOCHS, EARLY_STOPPING)
            results = trainer.evaluate(xTest, yTest)
            os.makedirs(f"{MODEL_OUT_DIR}/analysis/random_initialisation", exist_ok=True)
            with open(f"{MODEL_OUT_DIR}/analysis/random_initialisation/results.json", "w") as f:
                json.dump(results, f, indent=2)
            logger.info("---------Random Initialisation Analysis Completed---------")


    return final_model_test_results

if __name__=="__main__":
    main()

