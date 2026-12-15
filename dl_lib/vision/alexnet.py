import torch
from torch import nn

from dl_lib.nn.module import Module
from dl_lib.nn.sequential import Sequential


class AlexNet(Module):
    def __init__(self, in_channels: int = 3, num_classes: int = 10):
        self.features = Sequential(
            nn.Conv2d(in_channels, 96, kernel_size=11, stride=4, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),

            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.classifier = Sequential(
            nn.Flatten(),
            nn.Linear(256, 1024),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(1024, 1024),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def parameters(self) -> list[torch.Tensor]:
        return self.features.parameters() + self.classifier.parameters()

    def train(self) -> "AlexNet":
        super().train()
        self.features.train()
        self.classifier.train()
        return self

    def eval(self) -> "AlexNet":
        super().eval()
        self.features.eval()
        self.classifier.eval()
        return self

    def to(self, device: torch.device | str) -> "AlexNet":
        for section in (self.features, self.classifier):
            for layer in section.modules:
                layer.to(device)

        return self