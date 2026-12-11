from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]

METADATA_PATH = ROOT / "datasets" / "CEDAR" / "metadata.csv"
OUTPUT_PATH = ROOT / "datasets" / "CEDAR" / "split.csv"

SEED = 42

# Load metadata
df = pd.read_csv(METADATA_PATH)

# Check required columns
required = {
    "filename", "writer_id", "sample_id",
    "label", "forgery_type", "filepath"
}

if not required.issubset(df.columns):
    raise ValueError("Missing required columns in metadata.csv")

if len(df) != 2640 or df["writer_id"].nunique() != 55:
    raise ValueError("Unexpected dataset structure")

if df["filepath"].duplicated().any():
    raise ValueError("Duplicate image paths detected")

records = []

# Process each writer independently
for writer_id, group in df.groupby("writer_id"):

    genuine = group[group["label"] == "genuine"].sample(
        frac=1,
        random_state=SEED + int(writer_id)
    ).reset_index(drop=True)

    forged = group[group["label"] == "forged"].sample(
        frac=1,
        random_state=SEED + 1000 + int(writer_id)
    ).reset_index(drop=True)

    if len(genuine) != 24 or len(forged) != 24:
        raise ValueError(f"Invalid data for writer {writer_id}")

    # Five genuine reference signatures
    reference = genuine.iloc[:5]

    # Remaining genuine signatures
    genuine_query = genuine.iloc[5:]

    # Genuine: 13 train, 3 validation, 3 test
    # Forged: 16 train, 4 validation, 4 test

    partitions = [
        (reference, "reference"),

        (genuine_query.iloc[:13], "train"),
        (forged.iloc[:16], "train"),

        (genuine_query.iloc[13:16], "validation"),
        (forged.iloc[16:20], "validation"),

        (genuine_query.iloc[16:19], "test"),
        (forged.iloc[20:24], "test")
    ]

    for data, split_name in partitions:

        part = data.copy()

        part["split"] = split_name

        part["role"] = (
            "reference" if split_name == "reference"
            else "query"
        )

        records.append(part)

# Combine all records
split_df = pd.concat(records, ignore_index=True)

# Validate final distribution
expected = {
    "reference": 275,
    "train": 1595,
    "validation": 385,
    "test": 385
}

actual = split_df["split"].value_counts().to_dict()

if actual != expected:
    raise ValueError(f"Unexpected split distribution: {actual}")

# Save
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

split_df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("Dataset split completed!")
print("\nDistribution:")
print(split_df["split"].value_counts())

print("\nDistribution by label:")
print(pd.crosstab(split_df["split"], split_df["label"]))

print("\nNumber of writers:", split_df["writer_id"].nunique())
print("\nSaved to:", OUTPUT_PATH)