from __future__ import annotations

import argparse

import numpy as np

from flood_dl_arcgis.infer import load_model, predict_array, write_geotiff


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict flood probability for one synthetic tile.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tile", required=True)
    parser.add_argument("--out", default="outputs/flood_probability.tif")
    parser.add_argument("--crs", default="EPSG:3857")
    parser.add_argument("--pixel-size", type=float, default=1.0)
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    with np.load(args.tile) as tile:
        features = tile["features"]
    probability = predict_array(model, features)
    out = write_geotiff(probability, args.out, crs=args.crs, pixel_size=args.pixel_size)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
