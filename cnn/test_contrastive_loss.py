
import torch

from cnn.model import SignatureCNN
from cnn.siamese_model import SiameseNetwork
from cnn.contrastive_loss import ContrastiveLoss

# Create Siamese network
model = SiameseNetwork()

# Create loss function
criterion = ContrastiveLoss(margin=1.0)

# Test inputs
image_a = torch.randn(4, 1, 64, 64)
image_b = torch.randn(4, 1, 64, 64)

# Labels: positive, negative, positive, negative
labels = torch.tensor([1., 0., 1., 0.])

# Forward pass
embedding_a, embedding_b = model(image_a, image_b)

loss = criterion(
    embedding_a,
    embedding_b,
    labels
)

# Test backward pass
loss.backward()

print("Embedding A:", embedding_a.shape)
print("Embedding B:", embedding_b.shape)
print("Labels:", labels)
print("Contrastive Loss:", loss.item())
print("Backward pass: SUCCESS")
