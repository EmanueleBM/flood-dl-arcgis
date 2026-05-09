from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class FloodTileDataset(Dataset):
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.files = sorted(self.root.glob("tile_*.npz"))
        if not self.files:
            raise FileNotFoundError(f"No tile_*.npz files found in {self.root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        with np.load(self.files[index]) as tile:
            features = tile["features"].astype(np.float32)
            target = tile["target"].astype(np.float32)
        return torch.from_numpy(features), torch.from_numpy(target)
