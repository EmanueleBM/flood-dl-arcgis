from __future__ import annotations

import argparse
import json
from pathlib import Path

from flood_dl_arcgis.synthetic import CHANNEL_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(description="Create an educational ArcGIS .emd metadata file.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="outputs/flood_unet.emd")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    metadata = {
        "Framework": "PyTorch",
        "ModelType": "PixelClassification",
        "ModelName": "FloodUNet",
        "Description": "Educational flood probability U-Net. Requires a custom raster function for production ArcGIS inferencing.",
        "ModelFile": checkpoint.name,
        "ImageHeight": 128,
        "ImageWidth": 128,
        "ExtractBands": list(range(len(CHANNEL_NAMES))),
        "Classes": [
            {"Value": 0, "Name": "low_flood_probability", "Color": [52, 120, 180]},
            {"Value": 1, "Name": "high_flood_probability", "Color": [220, 55, 45]},
        ],
        "InputRastersProps": {
            "RasterCount": len(CHANNEL_NAMES),
            "BandNames": CHANNEL_NAMES,
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
