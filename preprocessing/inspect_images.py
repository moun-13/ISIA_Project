from pathlib import Path
import pandas as pd
import cv2

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / "datasets/CEDAR/split.csv")

samples = df[
    (df["split"] == "train")
].groupby("label").first()

for label, row in samples.iterrows():

    image_path = ROOT / row["filepath"]

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise FileNotFoundError(image_path)

    print("\nCategory:", label)
    print("Filename:", row["filename"])
    print("Image shape:", image.shape)
    print("Data type:", image.dtype)
    print("Minimum pixel:", image.min())
    print("Maximum pixel:", image.max())