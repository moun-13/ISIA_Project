from pathlib import Path
import cv2

# Project root
ROOT = Path(__file__).resolve().parents[1]

# Processed signatures
INPUT_DIR = ROOT / "datasets" / "CEDAR" / "processed" / "genuine"

# Output directory
OUTPUT_DIR = ROOT / "results" / "grid_test"

GRID_SIZE = 4
IMAGE_SIZE = 256
PATCH_SIZE = IMAGE_SIZE // GRID_SIZE


def extract_grid(image):

    if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("Image must be 256x256")

    patches = []

    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):

            y1 = row * PATCH_SIZE
            y2 = y1 + PATCH_SIZE

            x1 = col * PATCH_SIZE
            x2 = x1 + PATCH_SIZE

            patch = image[y1:y2, x1:x2]

            patch_id = row * GRID_SIZE + col

            patches.append((patch_id, patch))

    return patches


def main():

    # Select one genuine image
    images = sorted(INPUT_DIR.glob("*.png"))

    if not images:
        raise FileNotFoundError("No processed genuine images found")

    image_path = images[0]

    image = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise ValueError("Unable to load image")

    patches = extract_grid(image)

    sample_output = OUTPUT_DIR / image_path.stem
    sample_output.mkdir(parents=True, exist_ok=True)

    for patch_id, patch in patches:

        output_path = sample_output / f"patch_{patch_id:02d}.png"

        cv2.imwrite(str(output_path), patch)

    print("Grid extraction completed!")
    print("Image:", image_path.name)
    print("Original size:", image.shape)
    print("Number of patches:", len(patches))
    print("Patch size:", PATCH_SIZE, "x", PATCH_SIZE)
    print("Output:", sample_output)


if __name__ == "__main__":
    main()