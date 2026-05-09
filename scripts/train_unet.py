from __future__ import annotations

import argparse

from flood_dl_arcgis.train import train_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a U-Net flood probability model.")
    parser.add_argument("--data", default="data/synthetic")
    parser.add_argument("--out", default="runs/flood_unet")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--base-channels", type=int, default=32)
    args = parser.parse_args()

    checkpoint = train_model(
        data_dir=args.data,
        out_dir=args.out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        base_channels=args.base_channels,
    )
    print(f"Best checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
