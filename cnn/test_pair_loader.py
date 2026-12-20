
from pathlib import Path
from torch.utils.data import DataLoader

from cnn.pair_dataset import SignaturePairDataset

ROOT = Path(__file__).resolve().parents[1]

dataset = SignaturePairDataset(
    csv_path=ROOT / "datasets/CEDAR/pairs.csv",
    root=ROOT,
    split="train"
)

loader = DataLoader(
    dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

image_a, image_b, labels = next(iter(loader))

print("Image A:", image_a.shape)
print("Image B:", image_b.shape)
print("Labels:", labels)
print("Labels shape:", labels.shape)
