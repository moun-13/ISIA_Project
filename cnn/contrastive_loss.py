
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContrastiveLoss(nn.Module):

    def __init__(self, margin=1.0):
        super().__init__()
        self.margin = margin

    def forward(self, embedding_a, embedding_b, labels):

        # Calculate Euclidean distance
        distances = F.pairwise_distance(
            embedding_a,
            embedding_b,
            p=2
        )

        labels = labels.view(-1)

        # Positive pairs: minimize distance
        positive_loss = labels * distances.pow(2)

        # Negative pairs: enforce a minimum distance
        negative_loss = (
            (1 - labels) *
            F.relu(self.margin - distances).pow(2)
        )

        loss = 0.5 * (
            positive_loss + negative_loss
        )

        return loss.mean()
