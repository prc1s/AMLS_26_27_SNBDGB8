import torch

class Model_v1(torch.nn.Module):
    # Model Variant 1 Architecture
    def __init__(self, chanels_in=1, output= 2, dropout=0.2):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Conv2d(chanels_in, 32, kernel_size=3, padding=1,stride=1),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(),
            torch.nn.Conv2d(32, 32, kernel_size=2, padding=0,stride=2),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(),


            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1,stride=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(),
            torch.nn.Conv2d(64, 64, kernel_size=2, padding=0,stride=2),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(),

            torch.nn.Flatten(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(64 * 7 * 7, output)
        )
    def forward(self, x):
        return self.layers(x)

class Model_v2(torch.nn.Module):
    # Model Variant 2 Architecture
    def __init__(self, chanels_in=1, output= 2, dropout=0.2):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Conv2d(chanels_in, 32, kernel_size=3, padding=1,stride=1),
            torch.nn.BatchNorm2d(32),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),


            torch.nn.Conv2d(32, 64, kernel_size=3, padding=1,stride=1),
            torch.nn.BatchNorm2d(64),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),

            torch.nn.Flatten(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(64 * 7 * 7, output)
        )
    def forward(self, x):
        return self.layers(x)