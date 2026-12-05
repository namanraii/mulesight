"""Assemble scored edges into rings. The assembler does not read labels."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

_MAX_EDGES = 40
_MERGE_JACCARD = 0.5


@dataclass
class RingMember:
    node: str
    role: str
    inflow: float
    outflow: float


@dataclass
class Ring:
    ring_id: str
    score: float
    status: str
    first_ts: pd.Timestamp
    last_ts: pd.Timestamp
    typologies: list[str]
    members: list[RingMember]
    edge_ids: list[str]
    narrative: str
    evidence_edge_ids: list[str] = field(default_factory=list)

    def account_set(self) -> set[str]:
        return {member.node for member in self.members}


def _jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)


def _roles(edges: pd.DataFrame) -> list[RingMember]:
    inflow: dict[str, float] = {}
    outflow: dict[str, float] = {}
    in_deg: dict[str, int] = {}
    out_deg: dict[str, int] = {}
    nodes: set[str] = set()
    for row in edges.itertuples(index=False):
        src = str(row.from_node)
        dst = str(row.to_node)
        amount = float(row.amount_usd)
        nodes.add(src)
        nodes.add(dst)
        outflow[src] = outflow.get(src, 0.0) + amount
        inflow[dst] = inflow.get(dst, 0.0) + amount
        out_deg[src] = out_deg.get(src, 0) + 1
        in_deg[dst] = in_deg.get(dst, 0) + 1
    members: list[RingMember] = []
    for node in sorted(nodes):
        inn = inflow.get(node, 0.0)
        out = outflow.get(node, 0.0)
        ind = in_deg.get(node, 0)
        outd = out_deg.get(node, 0)
        if out > 0 and inn == 0:
            role = "source"
        elif inn > 0 and out == 0:
            role = "cash-out"
        elif ind >= 3 and outd == 0:
            role = "collector"
        elif ind >= 2 and outd >= 2 and inn > 0 and out > 0:
            role = "collector" if inn >= out else "mule"
        elif inn > 0 and out > 0 and 0.7 <= (out / inn) <= 1.3:
            role = "mule"
        elif ind >= 3:
            role = "collector"
        else:
            role = "mule" if inn > 0 and out > 0 else ("source" if out > inn else "cash-out")
        members.append(RingMember(node, role, inn, out))
    return members


def _typologies(edges: pd.DataFrame) -> list[str]:
    hits: list[str] = []
    out_count: dict[str, int] = {}
    in_count: dict[str, int] = {}
    out_amounts: dict[str, list[float]] = {}
    for row in edges.itertuples(index=False):
        src = str(row.from_node)
        dst = str(row.to_node)
        out_count[src] = out_count.get(src, 0) + 1
        in_count[dst] = in_count.get(dst, 0) + 1
        out_amounts.setdefault(src, []).append(float(row.amount_usd))
    if any(count >= 3 for count in out_count.values()):
        hits.append("fan-out")
    if any(count >= 3 for count in in_count.values()):
        hits.append("fan-in")
    both = set(in_count) | set(out_count)
    hub = any(in_count.get(node, 0) >= 2 and out_count.get(node, 0) >= 2 for node in both)
    if hub:
        hits.append("gather-scatter")
    fan_sources = {node for node, count in out_count.items() if count >= 2}
    fan_sinks = {node for node, count in in_count.items() if count >= 2}
    if fan_sources and fan_sinks and fan_sources.isdisjoint(fan_sinks):
        hits.append("scatter-gather")
    ordered = edges.sort_values(["ts", "row_order"], kind="mergesort")
    adj: dict[str, list[tuple[pd.Timestamp, str]]] = {}
    for row in ordered.itertuples(index=False):
        adj.setdefault(str(row.from_node), []).append((pd.Timestamp(row.ts), str(row.to_node)))
    if _has_time_cycle(adj):
        hits.append("cycle")
    if _has_chain(in_count, out_count):
        hits.append("stack")
    if _has_rapid(ordered):
        hits.append("rapid-pass-through")
    return hits


def _has_chain(in_count: dict[str, int], out_count: dict[str, int]) -> bool:
    middles = [
        node
        for node in set(in_count) | set(out_count)
        if in_count.get(node, 0) == 1 and out_count.get(node, 0) == 1
    ]
    return len(middles) >= 2


def _has_rapid(edges: pd.DataFrame) -> bool:
    incoming: dict[str, list[tuple[pd.Timestamp, float]]] = {}
    for row in edges.sort_values(["ts", "row_order"], kind="mergesort").itertuples(index=False):
        src = str(row.from_node)
        dst = str(row.to_node)
        ts = pd.Timestamp(row.ts)
        amount = float(row.amount_usd)
        for prior_ts, prior_amount in incoming.get(src, ()):
            dwell = (ts - prior_ts).total_seconds()
            if 0 <= dwell <= 3600 and prior_amount > 0 and 0.7 <= amount / prior_amount <= 1.3:
                return True
        incoming.setdefault(dst, []).append((ts, amount))
    return False


def _has_time_cycle(adj: dict[str, list[tuple[pd.Timestamp, str]]]) -> bool:
    def walk(node: str, start: str, last: pd.Timestamp, depth: int, seen: set[str]) -> bool:
        if depth > 6:
            return False
        for ts, nxt in adj.get(node, ()):
            if ts < last:
                continue
            if nxt == start and depth >= 2:
                return True
            if nxt not in seen and depth < 6:
                seen.add(nxt)
                if walk(nxt, start, ts, depth + 1, seen):
                    return True
                seen.remove(nxt)
        return False

    for start, hops in adj.items():
        if not hops:
            continue
        first = min(ts for ts, _ in hops)
        if walk(start, start, first - pd.Timedelta(seconds=1), 0, {start}):
            return True
    return False


def _narrative(members: list[RingMember], typologies: list[str], edges: pd.DataFrame) -> str:
    by_role: dict[str, list[str]] = {}
    for member in members:
        by_role.setdefault(member.role, []).append(member.node)
    span_hours = 0.0
    if len(edges):
        span = pd.Timestamp(edges["ts"].max()) - pd.Timestamp(edges["ts"].min())
        span_hours = span.total_seconds() / 3600
    tags = ", ".join(typologies) if typologies else "unclassified structure"
    sources = ", ".join(by_role.get("source", [])[:3]) or "none"
    cash = ", ".join(by_role.get("cash-out", [])[:3]) or "none"
    return (
        f"{len(members)} accounts over {span_hours:.1f}h match {tags}. "
        f"Sources: {sources}. Cash-out: {cash}. "
        f"Total value ${float(edges['amount_usd'].sum()):.0f}."
    )


def _component_edges(seeds: pd.DataFrame, pool: pd.DataFrame) -> list[pd.DataFrame]:
    if seeds.empty:
        return []
    seed_ids = set(seeds["tx_id"].astype(str))
    nodes = set(seeds["from_node"].astype(str)) | set(seeds["to_node"].astype(str))
    chosen = set(seed_ids)
    # Two expansion rounds over the support pool.
    for _ in range(2):
        touch = pool["from_node"].astype(str).isin(nodes) | pool["to_node"].astype(str).isin(nodes)
        extra = pool.loc[touch, "tx_id"].astype(str)
        new_ids = set(extra) - chosen
        if not new_ids:
            break
        chosen |= new_ids
        added = pool.loc[pool["tx_id"].astype(str).isin(new_ids)]
        nodes |= set(added["from_node"].astype(str)) | set(added["to_node"].astype(str))
    selected = pool.loc[pool["tx_id"].astype(str).isin(chosen)].copy()
    if selected.empty:
        return []
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    def union(left: str, right: str) -> None:
        parent[find(left)] = find(right)

    for row in selected.itertuples(index=False):
        union(str(row.from_node), str(row.to_node))
    groups: dict[str, list[str]] = {}
    for tx_id, src in zip(selected["tx_id"].astype(str), selected["from_node"].astype(str), strict=True):
        groups.setdefault(find(src), []).append(tx_id)
    components: list[pd.DataFrame] = []
    for tx_ids in groups.values():
        part = selected.loc[selected["tx_id"].astype(str).isin(tx_ids)].copy()
        if len(part) > _MAX_EDGES:
            part = part.sort_values("score", ascending=False).head(_MAX_EDGES)
        components.append(part)
    return components


def _ring_from_edges(edges: pd.DataFrame, ring_id: str) -> Ring:
    members = _roles(edges)
    typologies = _typologies(edges)
    scores = edges["score"].astype(float)
    span = pd.Timestamp(edges["ts"].max()) - pd.Timestamp(edges["ts"].min())
    compactness = 1.0 / (1.0 + span.total_seconds() / 86400)
    typology_bonus = 1.0 if typologies else 0.0
    score = float(0.5 * scores.mean() + 0.3 * scores.max() + 0.1 * compactness + 0.1 * typology_bonus)
    ranked = edges.sort_values("score", ascending=False)
    return Ring(
        ring_id=ring_id,
        score=score,
        status="open",
        first_ts=pd.Timestamp(edges["ts"].min()),
        last_ts=pd.Timestamp(edges["ts"].max()),
        typologies=typologies,
        members=members,
        edge_ids=edges["tx_id"].astype(str).tolist(),
        narrative=_narrative(members, typologies, edges),
        evidence_edge_ids=ranked["tx_id"].astype(str).head(5).tolist(),
    )


def assemble_rings(
    frame: pd.DataFrame,
    threshold: float,
    support: float | None = None,
) -> list[Ring]:
    """Group edges at or above `threshold`. Neighbors at or above `support` may join."""
    required = {"tx_id", "ts", "row_order", "from_node", "to_node", "amount_usd", "score"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Ring assembly missing columns: {sorted(missing)}")
    support_value = threshold if support is None else support
    seeds = frame.loc[frame["score"].astype(float) >= threshold]
    pool = frame.loc[frame["score"].astype(float) >= support_value]
    parts = _component_edges(seeds, pool)
    rings = [_ring_from_edges(part, f"ring-{index:04d}") for index, part in enumerate(parts)]
    return _merge(rings)


def _merge(rings: list[Ring]) -> list[Ring]:
    merged: list[Ring] = []
    for ring in sorted(rings, key=lambda item: item.score, reverse=True):
        placed = False
        for other in merged:
            if _jaccard(ring.account_set(), other.account_set()) >= _MERGE_JACCARD:
                other.edge_ids = list(dict.fromkeys(other.edge_ids + ring.edge_ids))
                other.score = max(other.score, ring.score)
                other.typologies = sorted(set(other.typologies + ring.typologies))
                other.narrative = ring.narrative if ring.score > other.score else other.narrative
                placed = True
                break
        if not placed:
            merged.append(ring)
    return merged


def validate_narrative(text: str, allowed_nodes: set[str]) -> list[str]:
    """Return account-like tokens in `text` that are not in the evidence set."""
    unknown: list[str] = []
    for token in text.replace(",", " ").replace(".", " ").split():
        if "|" not in token:
            continue
        if token not in allowed_nodes:
            unknown.append(token)
    return unknown
