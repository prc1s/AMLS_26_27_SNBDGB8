from Code.A.config import *
from Code.data_ingestion import DataIngestion
from Code.A.model_trainer import ModelTrainer
from Code.A.early_stopping_analysis import choose_failure_rate
from Code.A.hyperparameter_tunning_results_analysis import plot_hyperparameter_tunning_results
from Code.A.data_prep import DataPreperation
from Code.A.reduced_training_data_results import plot_reduced_training_data_results
import os, json

def main(run_early_stopping_analysis=False, run_hyperparameter_tunning_analysis=False, run_reduced_training_data_analysis=True, run_trained_from_random_initialisation_analysis=False):
    # Data Ingestion
    data_ingestion = DataIngestion()
    train, val, test = data_ingestion.ingest_breastmnist(DATA_DIR)

    # Test Set
    test_prep = DataPreperation(test)
    xTest = test_prep.get_x()
    yTest = test_prep.get_y()

    # Early Stopping Test -> results at Code/A/models/analysis/early_stopping and figure at A/figures/epoch_validationLoss.png
    if run_early_stopping_analysis:
        choose_failure_rate(train, val)

    # hyperparameter tunning on validation set for lr values and layers to see what is best -> Summary results at models/analysis/hyperparameter_tunning/summary.json
    if run_hyperparameter_tunning_analysis:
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

    # Try different train data size to see how it acts -> Results at models/analysis/reduced_training_data/results.json
    if run_reduced_training_data_analysis:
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



    # Final Model Training and Evaluation Against Test Set -> report at models/analysis/final_model_results/results.json
    
    # trainer = ModelTrainer(train, val)
    # trainer.train_layer(LAYER, BATCH_SIZE, LEARNING_RATE, EPOCHS, EARLY_STOPPING)
    # test_results = trainer.evaluate(xTest, yTest)
    # os.makedirs(f"{MODEL_OUT_DIR}/analysis/final_model_results", exist_ok=True)
    # with open(f"{MODEL_OUT_DIR}/analysis/final_model_results/results.json", "w") as f:
    #     json.dump(test_results, f, indent=2)
    


    return True

if __name__=="__main__":
    main()

