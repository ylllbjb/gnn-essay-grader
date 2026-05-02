from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import torch
from torch_geometric.data import Data

TOKEN_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")


def tokenize(text: str) -> list[str]:
    """Lowercase English tokenizer that keeps simple apostrophe words."""
    return TOKEN_PATTERN.findall(text.lower())


@dataclass
class Vocabulary:
    token_to_id: dict[str, int]

    @classmethod
    def build(
        cls,
        texts: list[str],
        min_frequency: int = 1,
        max_size: int = 5000,
    ) -> "Vocabulary":
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenize(text))

        tokens = [
            token
            for token, count in counts.most_common()
            if count >= min_frequency
        ][:max_size]
        return cls({token: index for index, token in enumerate(tokens)})

    @property
    def size(self) -> int:
        return len(self.token_to_id)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.token_to_id[token] for token in tokens if token in self.token_to_id]


def build_text_graph(
    text: str,
    vocabulary: Vocabulary,
    score: float | None = None,
    window_size: int = 3,
    include_self_loops: bool = True,
) -> Data:
    token_ids = vocabulary.encode(tokenize(text))
    if not token_ids:
        token_ids = [0] if vocabulary.size else []

    unique_ids = sorted(set(token_ids))
    if not unique_ids:
        x = torch.zeros((1, 1), dtype=torch.float32)
        edge_index = torch.tensor([[0], [0]], dtype=torch.long)
        data = Data(x=x, edge_index=edge_index)
        if score is not None:
            data.y = torch.tensor([score], dtype=torch.float32)
        return data

    local_index = {token_id: index for index, token_id in enumerate(unique_ids)}
    counts = Counter(token_ids)
    total_tokens = max(len(token_ids), 1)
    x = torch.tensor(
        [[token_id / max(vocabulary.size - 1, 1), counts[token_id] / total_tokens] for token_id in unique_ids],
        dtype=torch.float32,
    )

    edges: set[tuple[int, int]] = set()
    for start in range(len(token_ids)):
        right = min(start + window_size + 1, len(token_ids))
        for end in range(start + 1, right):
            source = local_index[token_ids[start]]
            target = local_index[token_ids[end]]
            edges.add((source, target))
            edges.add((target, source))

    if include_self_loops:
        for index in range(len(unique_ids)):
            edges.add((index, index))

    if not edges:
        edges.add((0, 0))

    edge_index = torch.tensor(sorted(edges), dtype=torch.long).t().contiguous()
    data = Data(x=x, edge_index=edge_index)
    if score is not None:
        data.y = torch.tensor([score], dtype=torch.float32)
    return data
