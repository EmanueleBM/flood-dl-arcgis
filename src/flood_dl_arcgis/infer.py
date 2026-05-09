from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from flood_dl_arcgis.model import FloodUNet


def load_model(checkpoint: str | Path, device: torch.device | None = None) -> FloodUNet:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint, map_location=device)
    model = FloodUNet(
        in_channels=int(state.get("in_channels", 7)),
        base_channels=int(state.get("base_channels", 32)),
    )
    model.load_state_dict(state["model_state"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_array(model: FloodUNet, features: np.ndarray, device: torch.device | None = None) -> np.ndarray:
    device = device or next(model.parameters()).device
    tensor = torch.from_numpy(features.astype(np.float32))[None].to(device)
    logits = model(tensor)
    probability = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
    return probability.astype(np.float32)


def write_geotiff(
    probability: np.ndarray,
    out_path: str | Path,
    crs: str = "EPSG:3857",
    pixel_size: float = 1.0,
) -> Path:
    import rasterio
    from rasterio.transform import from_origin

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    transform = from_origin(0.0, float(probability.shape[0]) * pixel_size, pixel_size, pixel_size)
    with rasterio.open(
        out,
        "w",
        driver="GTiff",
        height=probability.shape[0],
        width=probability.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=None,
    ) as dst:
        dst.write(probability, 1)
        dst.set_band_description(1, "flood_probability")
    return out
