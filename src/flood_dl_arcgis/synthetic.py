from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


CHANNEL_NAMES = [
    "elevation",
    "slope",
    "buildings",
    "streets",
    "imperviousness",
    "sewer_capacity",
    "rainfall",
]


@dataclass(frozen=True)
class SyntheticConfig:
    tile_size: int = 128
    n_tiles: int = 64
    seed: int = 7
    rainfall_min: float = 25.0
    rainfall_max: float = 95.0


def normalize01(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    low = float(values.min())
    high = float(values.max())
    if high - low < 1e-6:
        return np.zeros_like(values, dtype=np.float32)
    return (values - low) / (high - low)


def make_synthetic_tile(size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    x = x / max(size - 1, 1)
    y = y / max(size - 1, 1)

    elevation = 0.45 * x + 0.25 * y
    for _ in range(rng.integers(3, 7)):
        cx, cy = rng.uniform(0.0, 1.0, size=2)
        amp = rng.uniform(-0.35, 0.45)
        width = rng.uniform(0.05, 0.24)
        elevation += amp * np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2.0 * width**2)))
    elevation = normalize01(elevation)

    gy, gx = np.gradient(elevation)
    slope = normalize01(np.hypot(gx, gy))

    streets = np.zeros((size, size), dtype=np.float32)
    spacing = int(rng.integers(max(12, size // 10), max(18, size // 5)))
    street_width = int(rng.integers(2, 5))
    offset_x = int(rng.integers(0, spacing))
    offset_y = int(rng.integers(0, spacing))
    for col in range(offset_x, size, spacing):
        streets[:, max(0, col - street_width) : min(size, col + street_width + 1)] = 1.0
    for row in range(offset_y, size, spacing):
        streets[max(0, row - street_width) : min(size, row + street_width + 1), :] = 1.0

    buildings = np.zeros((size, size), dtype=np.float32)
    for _ in range(int(rng.integers(size // 2, size))):
        h = int(rng.integers(4, 13))
        w = int(rng.integers(4, 15))
        row = int(rng.integers(0, max(1, size - h)))
        col = int(rng.integers(0, max(1, size - w)))
        if streets[row : row + h, col : col + w].mean() < 0.25:
            buildings[row : row + h, col : col + w] = 1.0

    imperviousness = np.clip(0.15 + 0.55 * streets + 0.75 * buildings, 0.0, 1.0)
    sewer_capacity = np.clip(0.15 + 0.7 * streets + rng.normal(0.0, 0.08, (size, size)), 0.0, 1.0)
    rainfall_mm = float(rng.uniform(25.0, 95.0))
    rainfall = np.full((size, size), rainfall_mm / 100.0, dtype=np.float32)

    lowland = 1.0 - elevation
    obstruction = 0.20 * buildings + 0.10 * imperviousness
    runoff = rainfall * (0.35 + 0.65 * imperviousness)
    drainage = 0.55 * sewer_capacity + 0.25 * slope
    street_conveyance = 0.12 * streets * slope
    flood_score = runoff + 0.55 * lowland + obstruction - drainage - street_conveyance
    flood_probability = 1.0 / (1.0 + np.exp(-8.0 * (flood_score - 0.38)))
    flood_probability = normalize01(flood_probability)

    features = np.stack(
        [elevation, slope, buildings, streets, imperviousness, sewer_capacity, rainfall],
        axis=0,
    ).astype(np.float32)
    target = flood_probability[None, :, :].astype(np.float32)
    return features, target


def write_synthetic_dataset(out_dir: str | Path, config: SyntheticConfig) -> list[Path]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)
    files: list[Path] = []
    for idx in range(config.n_tiles):
        features, target = make_synthetic_tile(config.tile_size, rng)
        tile_path = out_path / f"tile_{idx:04d}.npz"
        np.savez_compressed(
            tile_path,
            features=features,
            target=target,
            channel_names=np.asarray(CHANNEL_NAMES),
        )
        files.append(tile_path)
    return files
