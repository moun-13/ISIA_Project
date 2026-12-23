
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from functools import lru_cache
from cnn.siamese_model import SiameseNetwork


# CONFIGURATION

ROOT = Path(__file__).resolve().parents[1]

METADATA = ROOT / "datasets/CEDAR/patches_split.csv"

CHECKPOINT = Path(
    "/content/drive/MyDrive/ISIA_Project/checkpoints/"
    "siamese_informative_checkpoint.pth"
)

OUTPUT_DIR = ROOT / "results/rl_episodes"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

INK_THRESHOLD = 230
BLANK_LIMIT = 0.005


# LOAD PATCHES

@lru_cache(maxsize=2048)
def load_patches(filepath):

    path = ROOT / filepath

    with np.load(path) as data:
        patches = data["patches"].copy()

    if patches.shape != (16, 64, 64):
        raise ValueError(f"Invalid patches: {filepath}")

    return patches


# EXTRACT CNN EMBEDDINGS

def encode_patches(model, patches):

    images = torch.from_numpy(
        patches.astype(np.float32) / 255.0
    ).unsqueeze(1).to(DEVICE)

    model.eval()

    with torch.inference_mode():
        embeddings = model.encoder(images)

    return embeddings.cpu().numpy()


# PREPARE REFERENCES

def prepare_references(model, reference_df):

    reference_cache = {}

    for writer, group in reference_df.groupby("writer_id"):

        references = list(
            group.sort_values("filename").itertuples(index=False)
        )

        if len(references) != 5:
            raise ValueError(
                f"Writer {writer} must have 5 references."
            )

        patches = np.stack([
            load_patches(row.patch_filepath)
            for row in references
        ])

        ink_ratios = (
            patches < INK_THRESHOLD
        ).mean(axis=(2, 3))

        embeddings = encode_patches(
            model,
            patches.reshape(80, 64, 64)
        ).reshape(5, 16, 64)

        reference_cache[int(writer)] = {
            "embeddings": embeddings,
            "ink_ratios": ink_ratios
        }

    return reference_cache


# BUILD ONE RL EPISODE

def build_episode(model, query, reference):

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

    ref_embeddings = reference["embeddings"]
    ref_ink = reference["ink_ratios"]

    # Distances: 5 references x 16 regions
    distances_matrix = np.linalg.norm(
        ref_embeddings - query_embeddings[None, :, :],
        axis=2
    )

    # A region is informative if either side contains ink
    valid_comparisons = (
        (ref_ink >= BLANK_LIMIT)
        | (query_ink[None, :] >= BLANK_LIMIT)
    )

    valid_regions = valid_comparisons.any(axis=0)

    # One distance per region
    region_distances = np.zeros(16, dtype=np.float32)

    for region in range(16):

        valid = valid_comparisons[:, region]

        if valid.any():

            region_distances[region] = np.median(
                distances_matrix[valid, region]
            )

    return {
        "distances": region_distances,
        "valid_regions": valid_regions.astype(bool),
        "label": 1 if query.label == "genuine" else 0,
        "writer_id": int(query.writer_id),
        "filename": query.filename
    }


# BUILD DATASET

def main():

    print("Device:", DEVICE)

    if not METADATA.exists():
        raise FileNotFoundError(METADATA)

    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    df = pd.read_csv(METADATA)

    reference_df = df[
        (df["split"] == "reference")
        & (df["label"] == "genuine")
    ]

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

    print("Siamese CNN loaded.")

    # Prepare reference profiles
    reference_cache = prepare_references(
        model,
        reference_df
    )

    print(
        "Reference profiles:",
        len(reference_cache)
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Separate all data splits
    for split in ["train", "validation", "test"]:

        queries = df[df["split"] == split]

        episodes = []

        print(
            f"\nBuilding {split}: {len(queries)} signatures"
        )

        for query in queries.itertuples(index=False):

            writer = int(query.writer_id)

            episode = build_episode(
                model,
                query,
                reference_cache[writer]
            )

            episodes.append(episode)

        # Save numeric arrays and metadata separately
        output_file = OUTPUT_DIR / f"{split}_episodes.npz"

        np.savez_compressed(
            output_file,
            distances=np.stack([
                ep["distances"] for ep in episodes
            ]),
            valid_regions=np.stack([
                ep["valid_regions"] for ep in episodes
            ]),
            labels=np.array([
                ep["label"] for ep in episodes
            ], dtype=np.int64),
            writer_ids=np.array([
                ep["writer_id"] for ep in episodes
            ]),
            filenames=np.array([
                ep["filename"] for ep in episodes
            ])
        )

        print("Saved:", output_file)

        print(
            "Informative regions per signature:",
            round(
                np.mean([
                    ep["valid_regions"].sum()
                    for ep in episodes
                ]),
                2
            )
        )

    print("\nRL EPISODES CREATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
