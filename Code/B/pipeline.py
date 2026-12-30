from Code.logger import setup_logging
import logging, json, os
import Code.B.config as config
from Code.B.trainer import ModelTrainer
from Code.data_ingestion import DataIngestion
from Code.B.data_prep import DataPreperation
from Code.B.hyperparameter_tunning_analysis import plot_hyperparameter_tunning_results
from Code.B.reduced_training_data_results import plot_reduced_training_data_results

def main(run_hyperparameter_tunning_analysis=False, run_reduced_training_data_analysis=False, run_augmentation_analysis=False, run_model_variants_comparison_analysis=True):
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

    
    if run_reduced_training_data_analysis:
        logger.info("---------Initiated Reduced Training Data Analysis---------")
        reduced_training_data_analysis_results = []
        for train_size in config.DATA_SIZES:
            trainer = ModelTrainer(config.CHOSEN_MODEL, config.FINAL_DROPOUT, train, val, train_size)
            trainer.train_model(config.FINAL_LEARNING_RATE)
            reduced_training_data_analysis_results.append({"train_size": train_size, "scores": trainer.evaluate(xTest, yTest)})
        os.makedirs(f"{config.MODELS_DIR}/analysis/reduced_training_data", exist_ok=True)
        with open(f"{config.MODELS_DIR}/analysis/reduced_training_data/results.json", "w") as f:
                json.dump(reduced_training_data_analysis_results, f, indent=2)
        
        # Plotting Results -> Figure at Code/B/figures/reduced_training_data_results.png
        plot_reduced_training_data_results(f"{config.MODELS_DIR}/analysis/reduced_training_data/results.json")
        logger.info("---------Reduced Training Data Analysis Completed---------")

    if run_augmentation_analysis:
        logger.info("---------Initiated Augmentation Analysis---------")
        trainer = ModelTrainer(config.CHOSEN_MODEL, config.FINAL_DROPOUT, train, val, 1, True )
        trainer.train_model(config.FINAL_LEARNING_RATE)
        augmentation_analysis_results = trainer.evaluate(xTest, yTest)
        os.makedirs(f"{config.MODELS_DIR}/analysis/augmentation_analysis", exist_ok=True)
        with open(f"{config.MODELS_DIR}/analysis/augmentation_analysis/results.json", "w") as f:
                json.dump(augmentation_analysis_results, f, indent=2)
        logger.info("---------Augmentation Analysis Completed---------")

    if run_model_variants_comparison_analysis:
        logger.info("---------Initiated Model Variants Comparison Analysis---------")
        res = []
        for model in config.BEST_MODELS:  
            trainer = ModelTrainer(model, config.BEST_MODELS[model]["dropout"], train, val)
            trainer.train_model(config.BEST_MODELS[model]["learning_rate"])
            res.append({"model":model,
                        "lr":config.BEST_MODELS[model]["learning_rate"],
                        "dropout": config.BEST_MODELS[model]["dropout"],
                        "scores":trainer.evaluate(xTest, yTest)
            })
        os.makedirs(f"{config.MODELS_DIR}/analysis/best_variants_comparison", exist_ok=True)
        with open(f"{config.MODELS_DIR}/analysis/best_variants_comparison/results.json", "w") as f:
            json.dump(res, f, indent=2)
        logger.info("---------Model Variants Comparison Analysis Completed---------")
         

    # Final Model Run
    logger.info("---------Initiated Final Model Training---------")
    trainer = ModelTrainer(config.CHOSEN_MODEL, config.FINAL_DROPOUT, train, val)
    trainer.train_model(config.FINAL_LEARNING_RATE)
    final_model_test_results = trainer.evaluate(xTest, yTest)
    os.makedirs(f"{config.MODELS_DIR}/analysis/final_model_results", exist_ok=True)
    with open(f"{config.MODELS_DIR}/analysis/final_model_results/results.json", "w") as f:
        json.dump(final_model_test_results, f, indent=2)
    logger.info("---------Final Model Training Completed---------")




    return self.evaluate(self.val_x, self.val_y)

if __name__=="__main__":
    main()


