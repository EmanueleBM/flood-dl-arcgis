from __future__ import annotations

import argparse

from flood_dl_arcgis.synthetic import SyntheticConfig, write_synthetic_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic urban flood tiles.")
    parser.add_argument("--tiles", type=int, default=64)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="data/synthetic")
    args = parser.parse_args()

    config = SyntheticConfig(tile_size=args.size, n_tiles=args.tiles, seed=args.seed)
    files = write_synthetic_dataset(args.out, config)
    print(f"Wrote {len(files)} tiles to {args.out}")


if __name__ == "__main__":
    main()
