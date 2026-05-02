from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DataConfig:
    train_csv: str
    text_column: str = "essay"
    score_column: str = "score"
    validation_split: float = 0.2
    random_seed: int = 42


@dataclass(frozen=True)
class GraphConfig:
    window_size: int = 3
    min_token_frequency: int = 1
    max_vocabulary_size: int = 5000
    include_self_loops: bool = True


@dataclass(frozen=True)
class ModelConfig:
    hidden_channels: int = 64
    num_layers: int = 2
    dropout: float = 0.2


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 16
    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    checkpoint_path: str = "checkpoints/best_model.pt"
    device: str = "auto"


@dataclass(frozen=True)
class AppConfig:
    data: DataConfig
    graph: GraphConfig
    model: ModelConfig
    training: TrainingConfig


def _section(raw: dict[str, Any], name: str) -> dict[str, Any]:
    value = raw.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"Config section '{name}' must be a mapping.")
    return value


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    if not isinstance(raw, dict):
        raise ValueError("Config file must contain a YAML mapping.")

    return AppConfig(
        data=DataConfig(**_section(raw, "data")),
        graph=GraphConfig(**_section(raw, "graph")),
        model=ModelConfig(**_section(raw, "model")),
        training=TrainingConfig(**_section(raw, "training")),
    )
