from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PATCH_DIR = ROOT / "datasets" / "CEDAR" / "patches"

files = list(PATCH_DIR.rglob("*.npz"))

counts = {
    "genuine": len(list((PATCH_DIR / "genuine").glob("*.npz"))),
    "forged": len(list((PATCH_DIR / "forged").glob("*.npz")))
}

errors = []

for file in files:
    try:
        with np.load(file) as data:
            if "patches" not in data:
                errors.append(file.name)
                continue

            if data["patches"].shape != (16, 64, 64):
                errors.append(file.name)

    except Exception:
        errors.append(file.name)

print("Genuine:", counts["genuine"])
print("Forged:", counts["forged"])
print("Total files:", len(files))
print("Expected patches:", len(files) * 16)
print("Invalid files:", len(errors))

if len(files) == 2640 and not errors:
    print("\nSUCCESS: All patches are valid!")
else:
    print("\nWARNING: Dataset verification failed.")