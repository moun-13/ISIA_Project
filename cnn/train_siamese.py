
from pathlib import Path

import random
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import torch.nn.functional as F

from cnn.siamese_model import SiameseNetwork
from cnn.contrastive_loss import ContrastiveLoss
from cnn.pair_dataset import SignaturePairDataset


# 1. Configuration
SEED = 42
BATCH_SIZE = 64
EPOCHS = 2
TRAIN_PER_CLASS = 5000
LEARNING_RATE = 0.001

MODEL_PATH = Path(
    "/content/drive/MyDrive/ISIA_Project/checkpoints/siamese_checkpoint.pth"
)

CSV_PATH = ROOT / "datasets" / "CEDAR" / "pairs_informative.csv"

MODEL_PATH = Path(
    "/content/drive/MyDrive/ISIA_Project/checkpoints/"
    "siamese_informative_checkpoint.pth"
)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# 2. Training function
def train_one_epoch(model, loader, criterion, optimizer):

    model.train()
    total_loss = 0.0

    for image_a, image_b, labels in loader:

        image_a = image_a.to(DEVICE)
        image_b = image_b.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        embedding_a, embedding_b = model(
            image_a, image_b
        )

        loss = criterion(
            embedding_a,
            embedding_b,
            labels
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

    return total_loss / len(loader.dataset)


# 3. Validation function
def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    positive_distances = []
    negative_distances = []

    with torch.no_grad():

        for image_a, image_b, labels in loader:

            image_a = image_a.to(DEVICE)
            image_b = image_b.to(DEVICE)
            labels = labels.to(DEVICE)

            embedding_a, embedding_b = model(
                image_a, image_b
            )

            loss = criterion(
                embedding_a, embedding_b, labels
            )

            distances = F.pairwise_distance(
                embedding_a, embedding_b
            )

            total_loss += loss.item() * labels.size(0)

            positive_distances.extend(
                distances[labels == 1].cpu().tolist()
            )

            negative_distances.extend(
                distances[labels == 0].cpu().tolist()
            )

    val_loss = total_loss / len(loader.dataset)

    pos_mean = (
        np.mean(positive_distances)
        if positive_distances else 0
    )

    neg_mean = (
        np.mean(negative_distances)
        if negative_distances else 0
    )

    return val_loss, pos_mean, neg_mean


# 4. Main
def main():

    set_seed(SEED)

    print("Device:", DEVICE)

    # Load training pairs
    train_dataset = SignaturePairDataset(
        CSV_PATH, ROOT, split="train"
    )

    # Balanced pilot subset: 5000 positive + 5000 negative
    pair_labels = train_dataset.df["pair_label"]

    rng = np.random.default_rng(SEED)

    positive_indices = np.where(
        pair_labels.to_numpy() == 1
    )[0]

    negative_indices = np.where(
        pair_labels.to_numpy() == 0
    )[0]

    if (
        len(positive_indices) < TRAIN_PER_CLASS
        or len(negative_indices) < TRAIN_PER_CLASS
    ):
        raise ValueError("Not enough pairs for pilot training")

    selected = np.concatenate([
        rng.choice(
            positive_indices,
            TRAIN_PER_CLASS,
            replace=False
        ),
        rng.choice(
            negative_indices,
            TRAIN_PER_CLASS,
            replace=False
        )
    ])

    rng.shuffle(selected)

    train_dataset = Subset(
        train_dataset,
        selected.tolist()
    )

    # Load validation pairs
    val_dataset = SignaturePairDataset(
        CSV_PATH, ROOT, split="validation"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    print("Training pairs:", len(train_dataset))
    print("Validation pairs:", len(val_dataset))

    # Build Siamese CNN
    model = SiameseNetwork().to(DEVICE)

    criterion = ContrastiveLoss(margin=1.0)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")

    # Training loop
    for epoch in range(EPOCHS):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss, pos_dist, neg_dist = evaluate(
            model,
            val_loader,
            criterion
        )

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Positive distance: {pos_dist:.4f}")
        print(f"Negative distance: {neg_dist:.4f}")

        # Save best checkpoint
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            MODEL_PATH.parent.mkdir(
                parents=True, exist_ok=True
            )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch + 1,
                    "validation_loss": val_loss
                },
                MODEL_PATH
            )

            print("Best model checkpoint saved!")

    print("\nTraining completed!")
    print("Best validation loss:", best_val_loss)
    print("Model:", MODEL_PATH)


if __name__ == "__main__":
    main()
