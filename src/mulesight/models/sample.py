"""Time-constrained one-hop neighborhoods for the edge classifier.

Neighbor edges are strictly earlier in causal order. The target edge is included
so the model can score it, and it is not written into the history until after
the neighborhood is built.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import pandas as pd

from mulesight.core.order import sort_causal

_FANOUT = 8


@dataclass(frozen=True)
class Subgraph:
    tx_id: str
    nodes: tuple[str, ...]
    ego: tuple[float, ...]
    # src local, dst local, log amount, source port, dest port
    edges: tuple[tuple[int, int, float, float, float], ...]
    target_src: int
    target_dst: int


def _ports(edges: list[tuple[int, int, float]]) -> list[tuple[int, int, float, float, float]]:
    out_rank: dict[int, int] = {}
    in_rank: dict[int, int] = {}
    numbered: list[tuple[int, int, float, float, float]] = []
    for src, dst, amount in edges:
        out_rank[src] = out_rank.get(src, 0) + 1
        in_rank[dst] = in_rank.get(dst, 0) + 1
        numbered.append((src, dst, amount, float(out_rank[src]), float(in_rank[dst])))
    return numbered


def _add(node: str, index: dict[str, int], nodes: list[str]) -> int:
    if node not in index:
        index[node] = len(nodes)
        nodes.append(node)
    return index[node]


def sample_neighborhoods(frame: pd.DataFrame, fanout: int = _FANOUT) -> list[Subgraph]:
    needed = {"tx_id", "ts", "row_order", "from_node", "to_node", "amount_usd"}
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"Neighborhood sampler missing columns: {sorted(missing)}")
    ordered = sort_causal(frame)
    recent_out: dict[str, deque[tuple[str, str, str, float]]] = {}
    recent_in: dict[str, deque[tuple[str, str, str, float]]] = {}
    graphs: list[Subgraph] = []

    for row in ordered.itertuples(index=False):
        sender = str(row.from_node)
        receiver = str(row.to_node)
        amount = math.log1p(float(row.amount_usd))
        collected: dict[str, tuple[str, str, str, float]] = {}
        for node in (sender, receiver):
            for item in recent_out.get(node, ()):
                collected[item[0]] = item
            for item in recent_in.get(node, ()):
                collected[item[0]] = item

        index: dict[str, int] = {}
        nodes: list[str] = []
        _add(sender, index, nodes)
        _add(receiver, index, nodes)
        local_edges: list[tuple[int, int, float]] = []
        for _tx_id, src, dst, log_amount in collected.values():
            local_edges.append((_add(src, index, nodes), _add(dst, index, nodes), log_amount))
        local_edges.append((index[sender], index[receiver], amount))
        ego = tuple(1.0 if node in {sender, receiver} else 0.0 for node in nodes)
        graphs.append(
            Subgraph(
                tx_id=str(row.tx_id),
                nodes=tuple(nodes),
                ego=ego,
                edges=tuple(_ports(local_edges)),
                target_src=index[sender],
                target_dst=index[receiver],
            )
        )
        record = (str(row.tx_id), sender, receiver, amount)
        recent_out.setdefault(sender, deque(maxlen=fanout)).append(record)
        recent_in.setdefault(receiver, deque(maxlen=fanout)).append(record)
    return graphs
