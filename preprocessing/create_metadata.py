from pathlib import Path
import re
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "datasets" / "CEDAR" / "raw"
OUTPUT = ROOT / "datasets" / "CEDAR" / "metadata.csv"

# Dataset folders and filename patterns
sources = [
    {
        "folder": DATASET / "full_org",
        "pattern": r"original_(\d+)_(\d+)",
        "label": "genuine",
        "forgery_type": "none"
    },
    {
        "folder": DATASET / "full_forg",
        "pattern": r"forgeries_(\d+)_(\d+)",
        "label": "forged",
        "forgery_type": "skilled"
    }
]

records = []
errors = []

# Read images
for source in sources:

    folder = source["folder"]
    pattern = source["pattern"]

    for image_path in sorted(folder.glob("*.png")):

        match = re.fullmatch(pattern, image_path.stem)

        if not match:
            errors.append(image_path.name)
            continue

        writer_id = int(match.group(1))
        sample_id = int(match.group(2))

        records.append({
            "filename": image_path.name,
            "writer_id": writer_id,
            "sample_id": sample_id,
            "label": source["label"],
            "forgery_type": source["forgery_type"],
            "filepath": image_path.relative_to(ROOT).as_posix()
        })

if errors:
    raise ValueError(f"Invalid filenames: {errors}")

# Create DataFrame
df = pd.DataFrame(records)

# Sort records
df = df.sort_values(
    by=["writer_id", "label", "sample_id"]
).reset_index(drop=True)

# Check distribution
summary = pd.crosstab(df["writer_id"], df["label"])

for label in ["genuine", "forged"]:
    if label not in summary.columns:
        summary[label] = 0

invalid = summary[
    (summary["genuine"] != 24) |
    (summary["forged"] != 24)
]

if len(df) != 2640 or len(summary) != 55 or not invalid.empty:
    raise ValueError("Dataset validation failed!")

# Save metadata
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

# Display results
print("Metadata created successfully!")
print("Total images:", len(df))
print("Writers:", df["writer_id"].nunique())
print("\nClass distribution:")
print(df["label"].value_counts())
print("\nFirst records:")
print(df.head(10).to_string(index=False))
print("\nSaved to:", OUTPUT)