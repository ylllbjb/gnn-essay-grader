from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from .config import load_config
from .dataset import build_dataset, load_essay_frame, split_frame
from .model import EssayGCN


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run_epoch(
    model: EssayGCN,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    total_graphs = 0

    for batch in loader:
        batch = batch.to(device)
        predictions = model(batch.x, batch.edge_index, batch.batch)
        loss = criterion(predictions, batch.y.view(-1))

        if is_training:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        total_graphs += batch.num_graphs

    return total_loss / max(total_graphs, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a GNN essay grader.")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    frame = load_essay_frame(config.data)
    train_frame, validation_frame = split_frame(frame, config.data)

    train_dataset = build_dataset(train_frame, config.data, config.graph)
    validation_dataset = build_dataset(
        validation_frame,
        config.data,
        config.graph,
        vocabulary=train_dataset.vocabulary,
    )

    train_loader = DataLoader(
        train_dataset.graphs,
        batch_size=config.training.batch_size,
        shuffle=True,
    )
    validation_loader = DataLoader(
        validation_dataset.graphs,
        batch_size=config.training.batch_size,
        shuffle=False,
    )

    device = resolve_device(config.training.device)
    model = EssayGCN(
        hidden_channels=config.model.hidden_channels,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )
    criterion = nn.MSELoss()

    best_validation_loss = float("inf")
    checkpoint_path = Path(config.training.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in tqdm(range(1, config.training.epochs + 1), desc="training"):
        train_loss = run_epoch(model, train_loader, criterion, device, optimizer)
        validation_loss = (
            run_epoch(model, validation_loader, criterion, device)
            if validation_dataset.graphs
            else train_loss
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "vocabulary": train_dataset.vocabulary.token_to_id,
                    "config": asdict(config),
                    "validation_loss": validation_loss,
                },
                checkpoint_path,
            )

        print(
            f"epoch={epoch:03d} train_mse={train_loss:.4f} "
            f"validation_mse={validation_loss:.4f}"
        )

    print(f"Best checkpoint saved to {checkpoint_path}")


if __name__ == "__main__":
    main()
