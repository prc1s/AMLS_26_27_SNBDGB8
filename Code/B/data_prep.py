import torch
from sklearn.model_selection import StratifiedKFold
import logging

class DataPreperation:
    # Prepares by transforming then batching it
    def __init__(self, dataset):
        self.logger = logging.getLogger(__name__)

        x = dataset.imgs
        y = dataset.labels[:,0]

        x = torch.tensor(x, dtype=torch.float32) / 255.0
        x = x.unsqueeze(1) # add channel dimension
        y = torch.tensor(y, dtype=torch.long)

        self.x = x
        self.y = y

        self.logger.info(f"Prepared data: x {tuple(self.x.shape)}, y {tuple(self.y.shape)}")
        return

    def get_x(self):
        return self.x

    def get_y(self):
        return self.y
    
    def stratisfied_batchs(self, batch_size, seed):
        # batch data with seed
        n_batches = max(2, len(self.y) // batch_size)
        folds = StratifiedKFold(n_splits=n_batches, shuffle=True, random_state=seed)
        for _, batch_idx in folds.split(self.x, self.y):
            yield self.x[batch_idx], self.y[batch_idx]
