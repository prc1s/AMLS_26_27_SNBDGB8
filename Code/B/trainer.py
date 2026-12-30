import copy
import json, os
import torch
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score, confusion_matrix, roc_auc_score
import Code.B.config as config
from Code.B.data_prep import DataPreperation
from Code.utils import get_device
from Code.augmentation import augment
from sklearn.model_selection import train_test_split
import numpy as np
import logging
import time
from Code.B.models import Model_v1, Model_v2

models = {
     "v1": Model_v1,
     "v2": Model_v2
}

class ModelTrainer:
    # Trains given model architecture with chosen settings
    def __init__(self, model_version, dropout, train_dataset, validation_dataset, train_size=1, augmentation=False):
            # init all variables needed
            self.logger = logging.getLogger(__name__)
    
            torch.manual_seed(config.SEED)
            self.device = get_device()
            self.train_size = train_size
            self.augment = augmentation
            self.dropout = dropout
            self.model_version = model_version
            
            if train_size<1:
                train_dataset = copy.deepcopy(train_dataset)
                labels = train_dataset.labels.ravel()
                idx, _ = train_test_split(np.arange(len(labels)), train_size=train_size, stratify=labels, random_state=config.SEED)
                train_dataset.imgs = train_dataset.imgs[idx]
                train_dataset.labels = train_dataset.labels[idx]
    
    
    
            self.train_dataset = train_dataset
            self.train_prep = DataPreperation(train_dataset)
            self.train_x = self.train_prep.get_x()
            self.train_y = self.train_prep.get_y()
    
            self.val_dataset = validation_dataset
            self.val_prep = DataPreperation(validation_dataset)
            self.val_x = self.val_prep.get_x()
            self.val_y = self.val_prep.get_y()
    
            self.model = models[model_version](dropout=self.dropout)
            self.model = self.model.to(self.device)


    def evaluate(self, x, y):
            # evaluate model and produce metrics
            self.model.eval()
            with torch.no_grad():
                logits = self.model(x.to(self.device))
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            y = y.numpy()
            return {
                "acc": accuracy_score(y, preds),
                "precision": precision_score(y, preds, pos_label=0),
                "recall": recall_score(y, preds, pos_label=0),
                "f1": f1_score(y, preds, pos_label=0),
                "confusion_matrix": confusion_matrix(y, preds).tolist(),
                "auc": roc_auc_score(y, probs),
    
            }
    

    def train_model(self, lr=1e-3, epochs=1000, batch_size=32, early_stopping=5):
        # train model and keep the best weights on validation loss
        start = time.time()
        self.logger.info(f"Starting: lr={lr}, batch={batch_size}, train_size={self.train_size}, augmentation={self.augment}, dropout={self.dropout}")

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr)
        loss_fn = torch.nn.CrossEntropyLoss()

        best_weights = None
        best_loss = float("inf")
        best_epoch = 0
        fails = 0
        all_train_losses = []
        all_validation_losses = []

        for epoch in range(epochs):
            self.model.train()
            batch_losses = []
            for x, y in self.train_prep.stratisfied_batchs(batch_size, epoch):
                if self.augment:
                    x = augment(x)
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                loss = loss_fn(self.model(x), y)
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.item())
            train_loss = sum(batch_losses) / len(batch_losses)

            self.model.eval()
            with torch.no_grad():
                scores = self.model(self.val_x.to(self.device)).cpu()
                val_loss = loss_fn(scores, self.val_y).item()
                val_acc = (scores.argmax(dim=1) == self.val_y).float().mean().item()

            all_train_losses.append(train_loss)
            all_validation_losses.append(val_loss)
            print(f"Epoch {epoch + 1}: train loss {train_loss:.3f}, val loss {val_loss:.3f}, val acc {val_acc:.3f}")

            if val_loss < best_loss:
                best_loss = val_loss
                best_weights = copy.deepcopy(self.model.state_dict())
                best_epoch = epoch + 1
                fails = 0
            else:
                fails += 1
                if early_stopping and fails >= early_stopping:
                    break

        train_time = time.time() - start
        self.model.load_state_dict(best_weights)
        scores = self.evaluate(self.val_x, self.val_y)

        os.makedirs(config.MODELS_DIR, exist_ok=True)
        file_path = f"{config.MODELS_DIR}/{self.model_version}_{lr}_{batch_size}_{self.train_size}_{self.augment}_{self.dropout}"
        torch.save(self.model.state_dict(), f"{file_path}.pt")
        with open(f"{file_path}.json", "w") as f:
            json.dump({
                "validation_losses": all_validation_losses,
                "train_losses": all_train_losses,
                "best_epoch": best_epoch,
                "train_time": train_time,
                "scores": scores,}, f, indent=2)


        self.logger.info(f"Finished: best epoch {best_epoch}, val loss {best_loss:.3f}, time {train_time:.1f}s")

        return scores