"""Artificial stars and lines for debugging only, not scientific evaluation."""
import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticTrails(Dataset):
    def __init__(self, count: int = 8, size: int = 64, seed: int = 42):
        if count < 1 or size < 16:
            raise ValueError("Use at least one image and image size >= 16.")
        self.count, self.size, self.seed = count, size, seed

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + index)
        size = self.size
        y, x = np.mgrid[:size, :size]
        image = rng.normal(0.08, 0.025, (size, size))
        for _ in range(12):
            sx, sy = rng.uniform(0, size, 2)
            image += rng.uniform(0.2, 0.6) * np.exp(-((x-sx)**2 + (y-sy)**2) / 1.5)
        mask = np.zeros((size, size), dtype=bool)
        # Retain a background-only example; this is still a deliberately easy toy dataset.
        if index % 4 != 3:
            angle = rng.uniform(0, np.pi)
            cx, cy = rng.uniform(size * 0.25, size * 0.75, 2)
            distance = np.abs((x-cx) * np.sin(angle) - (y-cy) * np.cos(angle))
            mask = distance <= 1.2
            image += 0.7 * np.exp(-(distance**2) / 1.1)
        image = np.clip(image, 0, 1).astype(np.float32)
        return torch.from_numpy(image[None]), torch.from_numpy(mask[None].astype(np.float32))
