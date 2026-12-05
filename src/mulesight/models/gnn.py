"""GINe-style edge classifier with reverse message passing, ego ids, and ports.

Neighborhoods are padded into batches so training stays on CPU without a
per-edge Python loop. PyTorch Geometric is not required.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch
from torch import nn

from mulesight.models.sample import Subgraph

torch.set_num_threads(1)

_MAX_NODES = 32
_MAX_EDGES = 24


@dataclass
class GNNConfig:
    hidden: int = 32
    layers: int = 2
    use_reverse: bool = True
    use_ego: bool = True
    use_ports: bool = True
    epochs: int = 6
    lr: float = 1e-3
    seed: int = 0


class MultiGINe(nn.Module):
    def __init__(self, config: GNNConfig):
        super().__init__()
        self.config = config
        node_in = 2 if config.use_ego else 1
        edge_in = 3 if config.use_ports else 1
        self.node_encoder = nn.Linear(node_in, config.hidden)
        self.edge_mlp = nn.Sequential(
            nn.Linear(config.hidden * 2 + edge_in, config.hidden),
            nn.ReLU(),
            nn.Linear(config.hidden, config.hidden),
        )
        update_in = config.hidden * (3 if config.use_reverse else 2)
        self.updates = nn.ModuleList(
            [nn.Sequential(nn.Linear(update_in, config.hidden), nn.ReLU()) for _ in range(config.layers)]
        )
        self.scorer = nn.Linear(config.hidden * 2 + 1, 1)

    def forward_batch(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        hidden = torch.relu(self.node_encoder(batch["node_x"]))
        edge_attr = batch["edge_attr"]
        src_index = batch["edge_src"]
        dst_index = batch["edge_dst"]
        mask = batch["edge_mask"].unsqueeze(-1)
        for update in self.updates:
            hidden_src = _gather_nodes(hidden, src_index)
            hidden_dst = _gather_nodes(hidden, dst_index)
            messages = self.edge_mlp(torch.cat([hidden_src, hidden_dst, edge_attr], dim=-1)) * mask
            incoming = _scatter(hidden, dst_index, messages)
            if self.config.use_reverse:
                outgoing = _scatter(hidden, src_index, messages)
                hidden = update(torch.cat([hidden, incoming, outgoing], dim=-1))
            else:
                hidden = update(torch.cat([hidden, incoming], dim=-1))
        batch_index = torch.arange(hidden.shape[0])
        source = hidden[batch_index, batch["target_src"]]
        dest = hidden[batch_index, batch["target_dst"]]
        return self.scorer(torch.cat([source, dest, batch["target_amount"]], dim=-1)).squeeze(-1)


def _gather_nodes(hidden: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    expanded = index.unsqueeze(-1).expand(-1, -1, hidden.shape[-1])
    return torch.gather(hidden, 1, expanded)


def _scatter(hidden: torch.Tensor, index: torch.Tensor, messages: torch.Tensor) -> torch.Tensor:
    output = torch.zeros_like(hidden)
    width = hidden.shape[-1]
    for slot in range(index.shape[1]):
        destination = index[:, slot].view(-1, 1, 1).expand(-1, 1, width)
        output.scatter_add_(1, destination, messages[:, slot].unsqueeze(1))
    return output


def _fit_edges(graph: Subgraph) -> tuple[list[str], list[tuple[int, int, float, float, float]]]:
    edges = list(graph.edges)
    target = edges[-1]
    neighbors = edges[:-1][-( _MAX_EDGES - 1) :]
    kept = neighbors + [target]
    used = {target[0], target[1]}
    for edge in neighbors:
        used.add(edge[0])
        used.add(edge[1])
    if len(used) <= _MAX_NODES and max(used, default=0) < _MAX_NODES:
        return list(graph.nodes), kept
    remap: dict[int, int] = {}
    nodes: list[str] = []

    def take(local: int) -> int:
        if local not in remap:
            remap[local] = len(nodes)
            nodes.append(graph.nodes[local] if local < len(graph.nodes) else str(local))
        return remap[local]

    trimmed = []
    for edge in kept:
        if len(remap) >= _MAX_NODES and edge[0] not in remap and edge[1] not in remap:
            continue
        trimmed.append((take(edge[0]), take(edge[1]), edge[2], edge[3], edge[4]))
    if not trimmed or trimmed[-1][:2] != (remap[target[0]], remap[target[1]]):
        trimmed.append((take(target[0]), take(target[1]), target[2], target[3], target[4]))
    return nodes, trimmed


def collate(graphs: list[Subgraph], config: GNNConfig) -> dict[str, torch.Tensor]:
    count = len(graphs)
    node_in = 2 if config.use_ego else 1
    edge_in = 3 if config.use_ports else 1
    node_x = torch.zeros(count, _MAX_NODES, node_in)
    edge_src = torch.zeros(count, _MAX_EDGES, dtype=torch.long)
    edge_dst = torch.zeros(count, _MAX_EDGES, dtype=torch.long)
    edge_attr = torch.zeros(count, _MAX_EDGES, edge_in)
    edge_mask = torch.zeros(count, _MAX_EDGES)
    target_src = torch.zeros(count, dtype=torch.long)
    target_dst = torch.zeros(count, dtype=torch.long)
    target_amount = torch.zeros(count, 1)
    for row, graph in enumerate(graphs):
        _nodes, edges = _fit_edges(graph)
        limit = min(len(_nodes), _MAX_NODES)
        ego = graph.ego if len(graph.ego) == len(graph.nodes) else tuple(1.0 for _ in graph.nodes)
        for local in range(limit):
            if config.use_ego:
                node_x[row, local, 0] = 1.0
                node_x[row, local, 1] = ego[local] if local < len(ego) else 0.0
            else:
                node_x[row, local, 0] = 1.0
        usable = edges[-_MAX_EDGES:]
        for slot, edge in enumerate(usable):
            edge_src[row, slot] = min(edge[0], _MAX_NODES - 1)
            edge_dst[row, slot] = min(edge[1], _MAX_NODES - 1)
            if config.use_ports:
                edge_attr[row, slot] = torch.tensor([edge[2], edge[3], edge[4]])
            else:
                edge_attr[row, slot, 0] = edge[2]
            edge_mask[row, slot] = 1.0
        target_src[row] = min(usable[-1][0], _MAX_NODES - 1)
        target_dst[row] = min(usable[-1][1], _MAX_NODES - 1)
        target_amount[row, 0] = usable[-1][2]
    return {
        "node_x": node_x,
        "edge_src": edge_src,
        "edge_dst": edge_dst,
        "edge_attr": edge_attr,
        "edge_mask": edge_mask,
        "target_src": target_src,
        "target_dst": target_dst,
        "target_amount": target_amount,
    }


def score_graphs(model: MultiGINe, graphs: list[Subgraph]) -> np.ndarray:
    model.eval()
    if not graphs:
        return np.zeros(0, dtype=np.float64)
    chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(graphs), 256):
            logits = model.forward_batch(collate(graphs[start : start + 256], model.config))
            chunks.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(chunks)


def fit_gnn(
    graphs: list[Subgraph],
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    config: GNNConfig,
) -> tuple[MultiGINe, np.ndarray]:
    """Train on a class-balanced subset of `train_mask`. Early stopping uses validation."""
    torch.manual_seed(config.seed)
    model = MultiGINe(config)
    train_index = _balanced_index(labels, train_mask, config.seed)
    labels_t = torch.tensor(labels, dtype=torch.float32)
    positives = max(float(labels[train_index].sum()), 1.0)
    negatives = float(len(train_index) - labels[train_index].sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([max(negatives, 1.0) / positives]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=1e-4)
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    best_auc = -1.0
    patience = 0
    val_graphs = [graphs[int(i)] for i in np.flatnonzero(val_mask)]
    val_labels = labels[val_mask]
    for epoch in range(config.epochs):
        model.train()
        order = train_index.copy()
        np.random.default_rng(config.seed + epoch).shuffle(order)
        for start in range(0, len(order), 128):
            chosen = order[start : start + 128]
            optimizer.zero_grad()
            logits = model.forward_batch(collate([graphs[int(i)] for i in chosen], config))
            loss = loss_fn(logits, labels_t[chosen])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        auc = _average_precision(val_labels, score_graphs(model, val_graphs))
        if auc > best_auc:
            best_auc = auc
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= 2:
                break
    model.load_state_dict(best_state)
    return model, score_graphs(model, graphs)


def _balanced_index(labels: np.ndarray, train_mask: np.ndarray, seed: int) -> np.ndarray:
    train_index = np.flatnonzero(train_mask)
    positive = train_index[labels[train_index] == 1]
    negative = train_index[labels[train_index] == 0]
    if len(positive) == 0:
        return train_index
    keep = min(len(negative), max(len(positive) * 6, 1))
    rng = np.random.default_rng(seed)
    picked = rng.choice(negative, size=keep, replace=False) if keep else negative[:0]
    return np.concatenate([positive, picked])


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(labels) == 0 or labels.sum() == 0 or labels.sum() == len(labels):
        return 0.0
    order = np.argsort(-scores)
    ranked = labels[order]
    hits = np.cumsum(ranked)
    precision = hits / np.arange(1, len(ranked) + 1)
    return float(precision[ranked == 1].mean()) if ranked.sum() else 0.0
