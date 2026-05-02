from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch_geometric.loader import DataLoader

from .checkpoint import load_checkpoint
from .config import load_config
from .dataset import build_dataset, load_essay_frame
from .model import EssayGCN
from .text_graph import Vocabulary
from .train import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained GNN essay grader.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint = load_checkpoint(Path(args.checkpoint))
    vocabulary = Vocabulary(checkpoint["vocabulary"])

    frame = load_essay_frame(config.data)
    dataset = build_dataset(frame, config.data, config.graph, vocabulary=vocabulary)
    loader = DataLoader(dataset.graphs, batch_size=config.training.batch_size, shuffle=False)

    device = resolve_device(config.training.device)
    model = EssayGCN(
        hidden_channels=config.model.hidden_channels,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions: list[float] = []
    labels: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch.x, batch.edge_index, batch.batch)
            predictions.extend(output.cpu().numpy().tolist())
            labels.extend(batch.y.view(-1).cpu().numpy().tolist())

    mse = mean_squared_error(labels, predictions)
    rmse = float(np.sqrt(mse))
    mae = mean_absolute_error(labels, predictions)
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE: {mae:.4f}")


if __name__ == "__main__":
    main()
