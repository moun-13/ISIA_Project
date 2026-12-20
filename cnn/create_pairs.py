
from pathlib import Path
from itertools import combinations
import random
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = ROOT / "datasets" / "CEDAR" / "patches_split.csv"
OUTPUT_CSV = ROOT / "datasets" / "CEDAR" / "pairs.csv"

SEED = 42
NUMBER_OF_PATCHES = 16

def main():

    # Load patch metadata
    df = pd.read_csv(INPUT_CSV)

    required_columns = {
        "writer_id",
        "label",
        "split",
        "patch_filepath"
    }

    if not required_columns.issubset(df.columns):
        raise ValueError("Missing columns in patches_split.csv")

    # Check patch files
    patch_files = df["patch_filepath"].dropna().unique()

    missing = [
        path for path in patch_files
        if not (ROOT / path).is_file()
    ]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} patch files are missing. "
            f"First missing: {missing[0]}"
        )

    records = []

    split_offsets = {
        "train": 0,
        "validation": 10000,
        "test": 20000
    }

    # Reference signatures are deliberately excluded.
    # They will be used later for writer-dependent verification.
    for split_name in ["train", "validation", "test"]:

        split_data = df[df["split"] == split_name]

        for writer_id, group in split_data.groupby("writer_id"):

            genuine = group[
                group["label"] == "genuine"
            ].to_dict("records")

            forged = group[
                group["label"] == "forged"
            ].to_dict("records")

            # Positive pairs: genuine vs genuine
            positive_candidates = list(
                combinations(genuine, 2)
            )

            # Negative pairs: genuine vs skilled forgery
            negative_candidates = [
                (g, f)
                for g in genuine
                for f in forged
            ]

            # Balance the two classes
            number = min(
                len(positive_candidates),
                len(negative_candidates)
            )

            if number == 0:
                raise ValueError(
                    f"Not enough pairs for writer {writer_id}, "
                    f"split {split_name}"
                )

            rng = random.Random(
                SEED + split_offsets[split_name] + int(writer_id)
            )

            positive_pairs = rng.sample(
                positive_candidates, number
            )

            negative_pairs = rng.sample(
                negative_candidates, number
            )

            selected_pairs = [
                (a, b, 1, "positive")
                for a, b in positive_pairs
            ]

            selected_pairs += [
                (a, b, 0, "negative")
                for a, b in negative_pairs
            ]

            # Each image pair generates 16 spatial patch pairs.
            for image_a, image_b, pair_label, pair_type in selected_pairs:

                for patch_index in range(NUMBER_OF_PATCHES):

                    records.append({
                        "writer_id": int(writer_id),
                        "split": split_name,
                        "filename_a": image_a["filename"],
                        "filename_b": image_b["filename"],
                        "patch_path_a": image_a["patch_filepath"],
                        "patch_path_b": image_b["patch_filepath"],
                        "patch_index": patch_index,
                        "pair_label": pair_label,
                        "pair_type": pair_type
                    })

    pairs_df = pd.DataFrame(records)

    # Shuffle records reproducibly
    pairs_df = pairs_df.sample(
        frac=1,
        random_state=SEED
    ).reset_index(drop=True)

    # Save pairs
    pairs_df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nPair generation completed!")
    print("\nPairs by split and type:")

    print(
        pd.crosstab(
            pairs_df["split"],
            pairs_df["pair_type"]
        )
    )

    print("\nTotal patch pairs:", len(pairs_df))
    print("Unique writers:", pairs_df["writer_id"].nunique())
    print("Saved to:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
