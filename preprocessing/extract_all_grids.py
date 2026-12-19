
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm

from grid_extraction import extract_grid

ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = ROOT / "datasets" / "CEDAR" / "processed_split.csv"
OUTPUT_DIR = ROOT / "datasets" / "CEDAR" / "patches"
OUTPUT_CSV = ROOT / "datasets" / "CEDAR" / "patches_split.csv"


def main():

    df = pd.read_csv(INPUT_CSV)

    patch_paths = []
    errors = []

    print("Starting grid extraction...")
    print("Total images:", len(df))

    for _, row in tqdm(df.iterrows(), total=len(df)):

        image_path = ROOT / row["processed_filepath"]

        try:
            image = cv2.imread(
                str(image_path),
                cv2.IMREAD_GRAYSCALE
            )

            if image is None:
                raise ValueError("Image could not be loaded")

            patches = extract_grid(image)

            patch_array = np.stack(
                [patch for _, patch in patches]
            )

            if patch_array.shape != (16, 64, 64):
                raise ValueError(
                    f"Invalid patch shape: {patch_array.shape}"
                )

            output_folder = OUTPUT_DIR / row["label"]
            output_folder.mkdir(parents=True, exist_ok=True)

            output_path = output_folder / (
                Path(row["filename"]).stem + ".npz"
            )

            np.savez_compressed(
                output_path,
                patches=patch_array
            )

            patch_paths.append(
                output_path.relative_to(ROOT).as_posix()
            )

        except Exception as error:
            errors.append({
                "filename": row["filename"],
                "error": str(error)
            })
            patch_paths.append(None)

    if errors:
        print("\nErrors:")
        for error in errors[:10]:
            print(error)

        raise RuntimeError(
            f"{len(errors)} images failed. "
            "Please correct them before continuing."
        )

    df["patch_filepath"] = patch_paths

    df.to_csv(
        OUTPUT_CSV,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nGrid extraction completed!")
    print("Images processed:", len(df))
    print("Patches per image: 16")
    print("Total patches:", len(df) * 16)
    print("Saved metadata:", OUTPUT_CSV)


if __name__ == "__main__":
    import cv2
    main()
