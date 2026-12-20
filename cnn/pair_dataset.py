
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset


@lru_cache(maxsize=2048)
def load_patches(path):

    with np.load(path) as data:
        patches = data["patches"].copy()

    if patches.shape != (16, 64, 64):
        raise ValueError(f"Invalid patches shape: {path}")

    return patches


class SignaturePairDataset(Dataset):

    def __init__(self, csv_path, root, split="train"):

        self.root = Path(root)
        df = pd.read_csv(csv_path)

        self.df = df[df["split"] == split].reset_index(drop=True)

        if self.df.empty:
            raise ValueError(f"No pairs found for split: {split}")

        print(f"Loaded {len(self.df)} pairs for {split}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        path_a = self.root / row["patch_path_a"]
        path_b = self.root / row["patch_path_b"]

        patches_a = load_patches(str(path_a))
        patches_b = load_patches(str(path_b))

        patch_index = int(row["patch_index"])

        image_a = patches_a[patch_index].astype(np.float32) / 255.0
        image_b = patches_b[patch_index].astype(np.float32) / 255.0

        image_a = torch.from_numpy(image_a).unsqueeze(0)
        image_b = torch.from_numpy(image_b).unsqueeze(0)

        label = torch.tensor(
            float(row["pair_label"]),
            dtype=torch.float32
        )

        return image_a, image_b, label
