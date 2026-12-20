
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

from cnn.siamese_model import SiameseNetwork
from cnn.pair_dataset import SignaturePairDataset

ROOT = Path("/content/ISIA_Project_fixed")

CSV_PATH = ROOT / "datasets/CEDAR/pairs_informative.csv"

CHECKPOINT = Path(
    "/content/drive/MyDrive/ISIA_Project/checkpoints/"
    "siamese_informative_checkpoint.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def collect_distances(model, loader):

    model.eval()
    distances_all = []
    labels_all = []

    with torch.no_grad():

        for image_a, image_b, labels in loader:

            image_a = image_a.to(DEVICE)
            image_b = image_b.to(DEVICE)

            emb_a, emb_b = model(image_a, image_b)

            distances = F.pairwise_distance(emb_a, emb_b)

            distances_all.extend(distances.cpu().numpy())
            labels_all.extend(labels.numpy())

    return (
        np.asarray(labels_all, dtype=int),
        np.asarray(distances_all)
    )


def main():

    print("Device:", DEVICE)

    model = SiameseNetwork().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print("Checkpoint loaded successfully!")

    # Validation
    val_dataset = SignaturePairDataset(
        CSV_PATH, ROOT, split="validation"
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=0
    )

    # Test
    test_dataset = SignaturePairDataset(
        CSV_PATH, ROOT, split="test"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=0
    )

    val_labels, val_distances = collect_distances(
        model, val_loader
    )

    # Select threshold on validation data
    fpr, tpr, thresholds = roc_curve(
        val_labels,
        -val_distances,
        pos_label=1
    )

    finite = np.isfinite(thresholds)

    best_index = np.argmax(
        (tpr - fpr)[finite]
    )

    distance_threshold = -thresholds[finite][best_index]

    print("Selected distance threshold:", distance_threshold)

    # Final evaluation on test data
    test_labels, test_distances = collect_distances(
        model, test_loader
    )

    predictions = (
        test_distances <= distance_threshold
    ).astype(int)

    print("\n========== TEST RESULTS ==========")

    print("Test pairs:", len(test_labels))

    print("Accuracy:",
          round(accuracy_score(test_labels, predictions), 4))

    print("Balanced Accuracy:",
          round(balanced_accuracy_score(test_labels, predictions), 4))

    print("Precision:",
          round(precision_score(test_labels, predictions, zero_division=0), 4))

    print("Recall:",
          round(recall_score(test_labels, predictions, zero_division=0), 4))

    print("F1-score:",
          round(f1_score(test_labels, predictions, zero_division=0), 4))

    print("ROC-AUC:",
          round(roc_auc_score(test_labels, -test_distances), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(test_labels, predictions, labels=[0, 1]))


if __name__ == "__main__":
    main()
