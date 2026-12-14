import copy
import json, os
import torch
import torchvision.models as models
from sklearn.metrics import precision_score, recall_score, accuracy_score, f1_score, confusion_matrix
from Code.A.config import DATA_DIR, MODEL_NAME, WEIGHTS, MODEL_OUT_DIR, EARLY_STOPPING_ANALYSIS_OUT_DIR, REDUCED_TRAINING_DATA_ANALYSIS_SEED
from Code.data_ingestion import DataIngestion
from Code.A.data_prep import DataPreperation
from Code.utils import get_device
from sklearn.model_selection import train_test_split
import numpy as np

class ModelTrainer:
    def __init__(self, train_dataset, validation_dataset, train_size=1):
        # init all variables needed

        self.device = get_device()
        self.train_size = train_size

        if train_size<1:
            train_dataset = copy.deepcopy(train_dataset)
            labels = train_dataset.labels.ravel()
            idx, _ = train_test_split(np.arange(len(labels)), train_size=train_size, stratify=labels, random_state=REDUCED_TRAINING_DATA_ANALYSIS_SEED)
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


        self.model = models.get_model(MODEL_NAME, weights=WEIGHTS)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, 2)
        self.name_to_layer = {
            "layer1":self.model.layer1,
            "layer2":self.model.layer2,
            "layer3":self.model.layer3,
            "layer4":self.model.layer4,
            "fc":self.model.fc,
            "all":self.model
        }
        self.model = self.model.to(self.device)

    def freeze_params(self):
        #freeze all params
        for param in self.model.parameters():
            param.requires_grad = False
        return

    def unfreeze_layer(self, model_layer):
        #unfreeze chosen layer to fune tune
        for param in model_layer.parameters():
            param.requires_grad = True
        return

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
        }

    def train_layer(self,layer, batch_size, lr, epochs, early_stopping):
        # start training based on chosen layer, batch size, learning rate, and number of epochs but it has early stopping
        if layer=="all":
            self.unfreeze_layer(self.name_to_layer[layer])
        else:
            self.freeze_params()
            self.unfreeze_layer(self.name_to_layer[layer])
            self.unfreeze_layer(self.name_to_layer["fc"])

        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)
        loss_function = torch.nn.CrossEntropyLoss()

        best_weights = None
        best_loss = float("inf")
        all_validation_scores = []
        if early_stopping:
            fails = 0

        for epoch in range(epochs):
            self.model.train()
            train_loss = 0
            for x, y in self.train_prep.stratisfied_batchs(batch_size, epoch):
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                loss = loss_function(self.model(x), y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(self.val_x.to(self.device))
                val_loss = loss_function(val_logits, self.val_y.to(self.device)).item()
                all_validation_scores.append(val_loss)

            if val_loss < best_loss:
                best_loss = val_loss
                best_weights = copy.deepcopy(self.model.state_dict())
                fails=0
            
            if early_stopping and val_loss > best_loss:
                fails+=1
                if fails>=early_stopping:
                    break

            print(f"Epoch {epoch}: train loss {train_loss}, val {val_loss}")

        self.model.load_state_dict(best_weights)
        os.makedirs(MODEL_OUT_DIR, exist_ok=True)
        file_path = f"{MODEL_OUT_DIR}/{layer}_{lr}_{epochs}_{batch_size}_{self.train_size}"
        
        if not early_stopping:
            os.makedirs(EARLY_STOPPING_ANALYSIS_OUT_DIR, exist_ok=True)
            file_path = f"{EARLY_STOPPING_ANALYSIS_OUT_DIR}/{layer}_{lr}_{epochs}_{batch_size}_{self.train_size}"
            torch.save(self.model.state_dict(), f"{file_path}.pt")
            with open(f"{file_path}.json", "w") as f:
                json.dump(all_validation_scores, f)
            return self.evaluate(self.val_x, self.val_y)

        

        torch.save(self.model.state_dict(), f"{file_path}.pt")
        with open(f"{file_path}.json", "w") as f:
            json.dump(all_validation_scores, f)
        
        return self.evaluate(self.val_x, self.val_y)

if __name__=="__main__":
    train, val, test = DataIngestion().ingest_breastmnist(DATA_DIR)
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
    with open(f"{MODEL_OUT_DIR}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)