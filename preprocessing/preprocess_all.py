
from pathlib import Path
import cv2
import pandas as pd

from image_preprocessing import crop_signature, normalize_image

ROOT = Path(__file__).resolve().parents[1]

SPLIT_FILE = ROOT / "datasets" / "CEDAR" / "split.csv"
OUTPUT_DIR = ROOT / "datasets" / "CEDAR" / "processed"
OUTPUT_CSV = ROOT / "datasets" / "CEDAR" / "processed_split.csv"

TARGET_SIZE = 256

def main():

    df = pd.read_csv(SPLIT_FILE)

    processed_paths = []
    errors = []

    total = len(df)

    print(f"Starting preprocessing of {total} images...")

    for index, row in df.iterrows():

        image_path = ROOT / row["filepath"]

        try:
            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                raise ValueError("Image loading failed")

            cropped, _, _ = crop_signature(image)

            normalized = normalize_image(
                cropped,
                size=TARGET_SIZE,
                margin=20
            )

            # Save in separate genuine / forged folders
            output_folder = OUTPUT_DIR / row["label"]
            output_folder.mkdir(parents=True, exist_ok=True)

            output_path = output_folder / row["filename"]

            success = cv2.imwrite(
                str(output_path),
                normalized
            )

            if not success:
                raise IOError("Image saving failed")

            processed_paths.append(
                output_path.relative_to(ROOT).as_posix()
            )

        except Exception as error:
            errors.append({
                "filename": row["filename"],
                "error": str(error)
            })
            processed_paths.append(None)

        if (index + 1) % 100 == 0:
            print(f"Processed: {index + 1}/{total}")

    if errors:
        print("\nErrors detected:")
        for error in errors[:20]:
            print(error)

        raise RuntimeError(
            f"{len(errors)} images failed. "
            "Correct errors before using the dataset."
        )

    # Add processed image paths to metadata
    df["processed_filepath"] = processed_paths

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nPreprocessing completed successfully!")
    print("Total processed:", len(df))
    print("Image size:", TARGET_SIZE, "x", TARGET_SIZE)
    print("Saved metadata:", OUTPUT_CSV)
    print("Saved images:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
