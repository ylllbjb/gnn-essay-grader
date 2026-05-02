from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

from .config import DataConfig, GraphConfig
from .text_graph import Vocabulary, build_text_graph


@dataclass
class EssayGraphDataset:
    graphs: list[Data]
    vocabulary: Vocabulary

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, index: int) -> Data:
        return self.graphs[index]


def load_essay_frame(config: DataConfig) -> pd.DataFrame:
    frame = pd.read_csv(Path(config.train_csv))
    required = {config.text_column, config.score_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required CSV columns: {sorted(missing)}")

    frame = frame[[config.text_column, config.score_column]].dropna()
    frame[config.text_column] = frame[config.text_column].astype(str)
    frame[config.score_column] = frame[config.score_column].astype(float)
    return frame


def build_dataset(
    frame: pd.DataFrame,
    data_config: DataConfig,
    graph_config: GraphConfig,
    vocabulary: Vocabulary | None = None,
) -> EssayGraphDataset:
    texts = frame[data_config.text_column].tolist()
    scores = frame[data_config.score_column].tolist()
    if vocabulary is None:
        vocabulary = Vocabulary.build(
            texts,
            min_frequency=graph_config.min_token_frequency,
            max_size=graph_config.max_vocabulary_size,
        )

    graphs = [
        build_text_graph(
            text=text,
            vocabulary=vocabulary,
            score=score,
            window_size=graph_config.window_size,
            include_self_loops=graph_config.include_self_loops,
        )
        for text, score in zip(texts, scores, strict=True)
    ]
    return EssayGraphDataset(graphs=graphs, vocabulary=vocabulary)


def split_frame(frame: pd.DataFrame, config: DataConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    if len(frame) < 2 or config.validation_split <= 0:
        return frame, frame.iloc[0:0].copy()

    return train_test_split(
        frame,
        test_size=config.validation_split,
        random_state=config.random_seed,
        shuffle=True,
    )
