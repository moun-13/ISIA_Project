git status
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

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


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

METADATA = ROOT / "datasets/CEDAR/patches_split.csv"

DRIVE_ROOT = Path(
    "/content/drive/MyDrive/ISIA_Project"
)

CHECKPOINT = (
    DRIVE_ROOT
    / "checkpoints"
    / "siamese_informative_checkpoint.pth"
)

OUTPUT = (
    DRIVE_ROOT
    / "data"
    / "full_signature_results.csv"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

INK_THRESHOLD = 230
BLANK_LIMIT = 0.005


# --------------------------------------------------
# LOAD PATCHES
# --------------------------------------------------

@lru_cache(maxsize=1024)
def load_patches(filepath):

    path = ROOT / filepath

    with np.load(path) as data:
        patches = data["patches"].copy()

    if patches.shape != (16, 64, 64):
        raise ValueError(
            f"Invalid patch shape: {filepath}"
        )

    return patches


# --------------------------------------------------
# CNN FEATURE EXTRACTION
# --------------------------------------------------

def encode_patches(model, patches):

    images = torch.from_numpy(
        patches.astype(np.float32) / 255.0
    ).unsqueeze(1).to(DEVICE)

    with torch.no_grad():
        embeddings = model.encoder(images)

    return embeddings.cpu().numpy()


# --------------------------------------------------
# MAIN SIGNATURE COMPARISON
# --------------------------------------------------

def calculate_signature_score(
    query,
    reference_embeddings,
    reference_ink,
    model
):

    query_patches = load_patches(
        query.patch_filepath
    )

    query_embeddings = encode_patches(
        model,
        query_patches
    )

    query_ink = (
        query_patches < INK_THRESHOLD
    ).mean(axis=(1, 2))

    # Five references x sixteen regions
    # Result shape: (5, 16)
    distances = np.linalg.norm(
        reference_embeddings - query_embeddings[None, :, :],
        axis=2
    )

    region_scores = []
    used_comparisons = 0

    for region in range(16):

        # Keep comparison if at least one patch
        # contains informative handwriting
        valid = (
            (reference_ink[:, region] >= BLANK_LIMIT)
            | (query_ink[region] >= BLANK_LIMIT)
        )

        if valid.any():

            region_scores.append(
                np.median(distances[valid, region])
            )

            used_comparisons += int(valid.sum())

    if not region_scores:
        raise ValueError(
            f"No informative regions: {query.filename}"
        )

    # Average the informative regional distances
    global_score = float(np.mean(region_scores))

    return (
        global_score,
        len(region_scores),
        used_comparisons
    )


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def main():

    print("Device:", DEVICE)

    if not METADATA.exists():
        raise FileNotFoundError(METADATA)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    df = pd.read_csv(METADATA)

    required = {
        "filename",
        "writer_id",
        "label",
        "split",
        "patch_filepath"
    }

    if not required.issubset(df.columns):
        raise ValueError(
            "Required metadata columns are missing."
        )

    # Load genuine reference signatures
    reference_rows = df[
        (df["split"] == "reference")
        & (df["label"] == "genuine")
    ]

    references_by_writer = {
        int(writer): list(group.itertuples(index=False))
        for writer, group in reference_rows.groupby("writer_id")
    }

    if len(references_by_writer) != 55:
        raise ValueError(
            "Reference writer count is not 55."
        )

    for writer, references in references_by_writer.items():

        if len(references) != 5:
            raise ValueError(
                f"Writer {writer}: expected 5 references."
            )

    # Load trained Siamese CNN
    model = SiameseNetwork().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Siamese model loaded successfully!")
    print("Reference writers:", len(references_by_writer))

    # Precompute reference embeddings
    # Each writer has 5 references x 16 patches
    print("\nPreparing reference embeddings...")

    reference_cache = {}

    for writer, references in references_by_writer.items():

        patches = np.stack([
            load_patches(row.patch_filepath)
            for row in references
        ])

        ink = (
            patches < INK_THRESHOLD
        ).mean(axis=(2, 3))

        embeddings = encode_patches(
            model,
            patches.reshape(80, 64, 64)
        ).reshape(5, 16, 64)

        reference_cache[writer] = (
            embeddings,
            ink
        )

    print("All 55 reference profiles prepared.")

    # Evaluate validation and test queries
    results = []

    for split in ["validation", "test"]:

        queries = df[df["split"] == split]

        print(
            f"\nEvaluating {split}: {len(queries)} signatures"
        )

        for query in queries.itertuples(index=False):

            writer = int(query.writer_id)

            ref_embeddings, ref_ink = (
                reference_cache[writer]
            )

            score, regions, comparisons = (
                calculate_signature_score(
                    query,
                    ref_embeddings,
                    ref_ink,
                    model
                )
            )

            label = (
                1 if query.label == "genuine" else 0
            )

            results.append({
                "filename": query.filename,
                "writer_id": writer,
                "split": split,
                "label": label,
                "score": score,
                "informative_regions": regions,
                "used_comparisons": comparisons
            })

    results = pd.DataFrame(results)

    # Select threshold using validation only
    validation = results[
        results["split"] == "validation"
    ]

    val_labels = validation["label"].to_numpy()
    val_scores = validation["score"].to_numpy()

    fpr, tpr, thresholds = roc_curve(
        val_labels,
        -val_scores,
        pos_label=1
    )

    finite = np.isfinite(thresholds)

    valid_indices = np.flatnonzero(finite)

    if len(valid_indices) == 0:
        raise ValueError(
            "No valid decision threshold."
        )

    best_index = valid_indices[
        np.argmax(
            (tpr - fpr)[finite]
        )
    ]

    distance_threshold = float(
        -thresholds[best_index]
    )

    print(
        "\nSelected validation threshold:",
        distance_threshold
    )

    # Final evaluation using test only
    test = results[
        results["split"] == "test"
    ]

    test_labels = test["label"].to_numpy()
    test_scores = test["score"].to_numpy()

    predictions = (
        test_scores <= distance_threshold
    ).astype(int)

    print("\n========== FULL SIGNATURE TEST ==========")

    print("Test signatures:", len(test))

    print(
        "Accuracy:",
        round(accuracy_score(test_labels, predictions), 4)
    )

    print(
        "Balanced Accuracy:",
        round(balanced_accuracy_score(test_labels, predictions), 4)
    )

    print(
        "Precision:",
        round(precision_score(test_labels, predictions, zero_division=0), 4)
    )

    print(
        "Recall:",
        round(recall_score(test_labels, predictions, zero_division=0), 4)
    )

    print(
        "F1-score:",
        round(f1_score(test_labels, predictions, zero_division=0), 4)
    )

    print(
        "ROC-AUC:",
        round(roc_auc_score(test_labels, -test_scores), 4)
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            test_labels,
            predictions,
            labels=[0, 1]
        )
    )

    # Save complete evaluation results to Google Drive
    results["prediction"] = np.nan

    test_indices = results["split"] == "test"

    results.loc[
        test_indices, "prediction"
    ] = predictions

    results["threshold"] = distance_threshold

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT,
        index=False
    )

    print("\nResults saved:", OUTPUT)
    print("\nFull signature evaluation completed!")


if __name__ == "__main__":
    main()
