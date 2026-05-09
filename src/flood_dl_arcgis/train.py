from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from flood_dl_arcgis.data import FloodTileDataset
from flood_dl_arcgis.model import FloodUNet


def train_model(
    data_dir: str | Path,
    out_dir: str | Path,
    epochs: int = 8,
    batch_size: int = 8,
    learning_rate: float = 1e-3,
    base_channels: int = 32,
    seed: int = 7,
) -> Path:
    torch.manual_seed(seed)
    dataset = FloodTileDataset(data_dir)
    train_count = max(1, int(0.85 * len(dataset)))
    val_count = len(dataset) - train_count
    train_ds, val_ds = random_split(
        dataset,
        [train_count, val_count],
        generator=torch.Generator().manual_seed(seed),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FloodUNet(in_channels=7, base_channels=base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size) if val_count else None

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    checkpoint_path = out_path / "model.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for features, target in tqdm(train_loader, desc=f"epoch {epoch}/{epochs}"):
            features = features.to(device)
            target = target.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = loss_fn(logits, target)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * features.size(0)

        train_loss /= len(train_loader.dataset)
        val_loss = evaluate(model, val_loader, loss_fn, device) if val_loader else train_loss
        print(f"epoch={epoch} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        if val_loss <= best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "in_channels": 7,
                    "base_channels": base_channels,
                    "best_val_loss": best_val,
                },
                checkpoint_path,
            )

    return checkpoint_path


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    for features, target in loader:
        features = features.to(device)
        target = target.to(device)
        loss = loss_fn(model(features), target)
        total += float(loss.item()) * features.size(0)
    return total / len(loader.dataset)
