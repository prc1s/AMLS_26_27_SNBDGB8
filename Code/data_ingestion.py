import logging
import os
from medmnist import BreastMNIST

class DataIngestion:
    # Adds data to Datasets folder if its not there to cache later and returns train, validation and test sets
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def ingest_breastmnist(self, data_dir):

        os.makedirs(data_dir, exist_ok=True)

        train_dataset = BreastMNIST(split='train', download=True, root=data_dir)
        val_dataset = BreastMNIST(split='val', download=True, root=data_dir)
        test_dataset = BreastMNIST(split='test', download=True, root=data_dir)

        self.logger.info(f"Training Dataset Size: {len(train_dataset.imgs)}")
        self.logger.info(f"Validation Dataset Size: {len(val_dataset.imgs)}")
        self.logger.info(f"Test Dataset Size: {len(test_dataset.imgs)}")
        self.logger.info(f"Data ingested into {data_dir}")

        return train_dataset, val_dataset, test_dataset


if __name__ == "__main__":
    # Test
    data_dir = "Datasets"
    data_ingestion = DataIngestion()
    train_dataset, val_dataset, test_dataset = data_ingestion.ingest_breastmnist(data_dir)
    