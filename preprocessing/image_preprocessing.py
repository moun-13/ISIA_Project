
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[1]

METADATA = ROOT / "datasets" / "CEDAR" / "split.csv"
OUTPUT = ROOT / "results" / "preprocessing"

TARGET_SIZE = 256
CONTENT_MARGIN = 20

                              
def crop_signature(image, padding_ratio=0.05):
    """
    Detect the signature and crop around its foreground pixels.
    Keep a safety margin to avoid cutting signature strokes.
    """

    # Automatic threshold using Otsu
    threshold, binary = cv2.threshold(
        image,
        0,
        255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    # Find foreground coordinates
    ys, xs = np.where(binary > 0)

    if len(xs) == 0 or len(ys) == 0:
        raise ValueError("No signature detected in image.")

    # Bounding box
    x_min = int(xs.min())
    x_max = int(xs.max())
    y_min = int(ys.min())
    y_max = int(ys.max())

    width = x_max - x_min + 1
    height = y_max - y_min + 1

    # Add safety padding
    padding = max(8, int(max(width, height) * padding_ratio))

    # Keep coordinates inside original image
    x1 = max(0, x_min - padding)
    y1 = max(0, y_min - padding)
    x2 = min(image.shape[1], x_max + padding + 1)
    y2 = min(image.shape[0], y_max + padding + 1)

    cropped = image[y1:y2, x1:x2]

    return cropped, threshold, (x1, y1, x2, y2)


def normalize_image(image, size=256, margin=20):
    """
    Resize while preserving aspect ratio.
    Place the signature on a white square canvas.
    """

    height, width = image.shape

    available = size - 2 * margin

    scale = min(
        available / width,
        available / height
    )

    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))

    interpolation = (
        cv2.INTER_AREA if scale < 1
        else cv2.INTER_CUBIC
    )

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=interpolation
    )

    # White background
    canvas = np.full(
        (size, size),
        255,
        dtype=np.uint8
    )

    # Center signature
    x = (size - new_width) // 2
    y = (size - new_height) // 2

    canvas[y:y + new_height, x:x + new_width] = resized

    return canvas


def main():

    df = pd.read_csv(METADATA)

    # One example per category
    samples = (
        df[df["split"] == "train"]
        .sort_values("filename")
        .groupby("label")
        .head(1)
    )

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for _, row in samples.iterrows():

        image_path = ROOT / row["filepath"]

        # Load grayscale image
        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise FileNotFoundError(image_path)

        # Crop signature
        cropped, threshold, bbox = crop_signature(image)

        # Normalize cropped signature
        normalized = normalize_image(
            cropped,
            size=TARGET_SIZE,
            margin=CONTENT_MARGIN
        )

        # Save cropped and normalized images
        crop_path = OUTPUT / f"{row['label']}_cropped.png"
        normalized_path = OUTPUT / f"{row['label']}_normalized.png"

        cv2.imwrite(str(crop_path), cropped)
        cv2.imwrite(str(normalized_path), normalized)

        print("\nCategory:", row["label"])
        print("Original:", image.shape)
        print("Crop:", cropped.shape)
        print("Otsu threshold:", threshold)
        print("Bounding box:", bbox)
        print("Normalized:", normalized.shape)
        print("Saved:", normalized_path)

    print("\nCrop and normalization test completed!")


if __name__ == "__main__":
    main()
