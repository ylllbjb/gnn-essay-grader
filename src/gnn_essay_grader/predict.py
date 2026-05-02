from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from .checkpoint import load_checkpoint
from .config import load_config
from .model import EssayGCN
from .text_graph import Vocabulary, build_text_graph
from .train import resolve_device


def predict_texts(
    texts: list[str],
    checkpoint_path: str | Path,
    config_path: str | Path,
) -> list[float]:
    config = load_config(config_path)
    checkpoint = load_checkpoint(checkpoint_path)
    vocabulary = Vocabulary(checkpoint["vocabulary"])

    graphs = [
        build_text_graph(
            text=text,
            vocabulary=vocabulary,
            window_size=config.graph.window_size,
            include_self_loops=config.graph.include_self_loops,
        )
        for text in texts
    ]
    loader = DataLoader(graphs, batch_size=config.training.batch_size, shuffle=False)

    device = resolve_device(config.training.device)
    model = EssayGCN(
        hidden_channels=config.model.hidden_channels,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = model(batch.x, batch.edge_index, batch.batch)
            predictions.extend(output.cpu().numpy().tolist())
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict essay scores with a trained model.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text")
    parser.add_argument("--input")
    parser.add_argument("--output", default="outputs/predictions.csv")
    args = parser.parse_args()

    if not args.text and not args.input:
        parser.error("Provide either --text or --input.")

    if args.text:
        score = predict_texts([args.text], args.checkpoint, args.config)[0]
        print(f"Predicted score: {score:.2f}")
        return

    frame = pd.read_csv(args.input)
    config = load_config(args.config)
    if config.data.text_column not in frame.columns:
        raise ValueError(f"Input CSV must contain '{config.data.text_column}'.")

    frame["predicted_score"] = predict_texts(
        frame[config.data.text_column].astype(str).tolist(),
        args.checkpoint,
        args.config,
    )
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    main()
