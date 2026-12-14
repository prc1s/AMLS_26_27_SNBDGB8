import torch
from sklearn.model_selection import StratifiedKFold
from Code.logger import setup_logging
import logging

class DataPreperation:
    def __init__(self, dataset):
        setup_logging("data_preperation")
        self.logger = logging.getLogger(__name__)

        x = dataset.imgs
        y = dataset.labels[:,0]

        x = torch.tensor(x, dtype=torch.float32) / 255.0
        x = x.unsqueeze(1) # add channel dimension
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode='bilinear') # resize to 224x224 because model was trained on it
        x = x.repeat(1, 3, 1, 1) # because the model expects 3 channels
        model_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        model_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x = (x - model_mean) / model_std
        y = torch.tensor(y, dtype=torch.long)

        self.x = x
        self.y = y

        self.logger.info(f"Prepared data: x {tuple(self.x.shape)}, y {tuple(self.y.shape)}")
        self.logger.info(f"Pixel range after normalisation: [{self.x.min():.2f}, {self.x.max():.2f}], mean {self.x.mean():.3f}, std {self.x.std():.3f}")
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
