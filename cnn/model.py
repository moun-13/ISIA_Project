
import torch
import torch.nn as nn
import torch.nn.functional as F


class SignatureCNN(nn.Module):

    def __init__(self, embedding_dim=64):

        super(SignatureCNN, self).__init__()

        # Convolutional block 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Convolutional block 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Convolutional block 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # Global Average Pooling
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Feature extraction
        self.fc = nn.Linear(128, embedding_dim)

    def forward(self, x):

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        x = self.pool(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        # Normalize embeddings
        x = F.normalize(x, p=2, dim=1)

        return x
