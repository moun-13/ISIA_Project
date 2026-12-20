import torch
import torch.nn as nn

from cnn.model import SignatureCNN


class SiameseNetwork(nn.Module):

    def __init__(self, embedding_dim=64):

        super(SiameseNetwork, self).__init__()

        # Shared CNN encoder
        self.encoder = SignatureCNN(
            embedding_dim=embedding_dim
        )

    def forward(self, image_a, image_b):

        # Extract features from both images
        embedding_a = self.encoder(image_a)
        embedding_b = self.encoder(image_b)

        return embedding_a, embedding_b