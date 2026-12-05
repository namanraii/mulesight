"""In-process window, SQLite audit log, and model scoring.

Redis and Neo4j are optional deployment services. The console talks to this
workspace, which answers the same queries from the edges it has scored.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from mulesight.core.asof import asof_edge_features
from mulesight.core.ingest import ingest_frame
from mulesight.models.boost import feature_matrix
from mulesight.models.rules import rule_frame
from mulesight.rings.assemble import Ring, assemble_rings, validate_narrative

_REQUIRED = {
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_paid",
    "payment_currency",
    "payment_format",
}


def _now() -> str:
    return datetime.now(UTC).isoformat()


class Workspace:
    def __init__(self, db_path: Path, artifact_dir: Path | None = None):
        self.db_path = db_path
        self.artifact_dir = artifact_dir
        self.rows: list[dict[str, object]] = []
        self.seen: set[str] = set()
        self.score_cache: dict[str, float] = {}
        self.gnn_cache: dict[str, float] = {}
        self.rings: dict[str, Ring] = {}
        self.threshold = 0.5
        self.support = 0.2
        self._booster = None
        self._gnn = None
        self._gnn_config = None
        self._stack = None
        self._listeners: list = []
        self._held_frame: pd.DataFrame | None = None
        self.source_name = "empty"
        self._init_db()
        self._load_models()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rings (
                    ring_id TEXT PRIMARY KEY,
                    score REAL,
                    status TEXT,
                    payload TEXT,
                    updated_at TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS case_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ring_id TEXT,
                    action TEXT,
                    notes TEXT,
                    created_at TEXT
                )
                """
            )

    def _load_models(self) -> None:
        if self.artifact_dir is None:
            return
        lgbm_path = self.artifact_dir / "lightgbm.txt"
        if lgbm_path.exists():
            import lightgbm as lgb

            self._booster = lgb.Booster(model_file=str(lgbm_path))
        gnn_path = self.artifact_dir / "gnn.pt"
        if gnn_path.exists():
            import torch

            from mulesight.models.gnn import GNNConfig, MultiGINe

            blob = torch.load(gnn_path, map_location="cpu", weights_only=False)
            self._gnn_config = GNNConfig(**blob["config"])
            self._gnn = MultiGINe(self._gnn_config)
            self._gnn.load_state_dict(blob["state"])
            self._gnn.eval()
        stack_path = self.artifact_dir / "stack.pkl"
        if stack_path.exists():
            with stack_path.open("rb") as handle:
                payload = pickle.load(handle)
            self._stack = payload.get("model")
            self.threshold = float(payload.get("threshold", self.threshold))

    def model_status(self) -> dict[str, object]:
        return {
            "rules": True,
            "lightgbm": self._booster is not None,
            "gnn": self._gnn is not None,
            "stack": self._stack is not None,
            "threshold": self.threshold,
            "active": "stack" if self._stack is not None else "rules",
            "source": self.source_name,
        }

    def subscribe(self, listener) -> None:
        self._listeners.append(listener)

    def _emit(self, payload: dict) -> None:
        for listener in list(self._listeners):
            listener(payload)

    def reset(self) -> None:
        self.rows.clear()
        self.seen.clear()
        self.score_cache.clear()
        self.gnn_cache.clear()
        self.rings.clear()
        self._held_frame = None
        self.source_name = "empty"

    def load_demo(self) -> dict[str, object]:
        from mulesight.api.demo import demo_transactions

        self.reset()
        loaded = self.add_transactions(demo_transactions())
        self.source_name = "scripted day"
        return loaded

    def load_ibm_patterns(self, path: Path) -> dict[str, object]:
        """Load labeled laundering rings from an IBM patterns file.

        These are dataset labels. The score ranks a ring by its dollar size.
        It is not the output of the trained stack.
        """
        import math

        from mulesight.core.ingest import ingest_frame
        from mulesight.core.patterns import pattern_transactions
        from mulesight.rings.assemble import assemble_rings

        if not path.is_file():
            raise FileNotFoundError(path)
        raw, patterns = pattern_transactions(path.read_text())
        if raw.empty:
            raise ValueError(f"No laundering rows in {path}")
        self.reset()
        result = ingest_frame(raw, patterns)
        self._held_frame = result.frame
        self.seen = set(result.frame["tx_id"].astype(str))
        groups = [
            (pattern_id, group)
            for pattern_id, group in result.frame.groupby("pattern_id", sort=False)
            if not pd.isna(pattern_id)
        ]
        totals = {pattern_id: float(group["amount_usd"].sum()) for pattern_id, group in groups}
        largest = max(totals.values(), default=1.0)
        largest_log = math.log10(max(largest, 10.0))
        rings = []
        for pattern_id, group in groups:
            part = group.copy()
            total = totals[pattern_id]
            part["score"] = 1.0
            built = assemble_rings(part, threshold=0.5, support=0.5)
            if not built:
                continue
            ring = built[0]
            ring.ring_id = str(pattern_id)
            ring.score = math.log10(max(total, 10.0)) / largest_log
            ring.narrative = (
                f"Labeled IBM HI-Small {', '.join(ring.typologies) or 'pattern'}. "
                f"{len(part)} transfers, {total:,.0f} USD. "
                "This ring comes from the dataset's pattern file, not from the trained model."
            )
            rings.append(ring)
            for tx_id in ring.edge_ids:
                self.score_cache[str(tx_id)] = ring.score
        self.rings = {ring.ring_id: ring for ring in rings}
        self.source_name = "IBM HI-Small labels"
        self._emit({"type": "rings", "rings": self.list_rings()})
        return {
            "accepted": int(len(result.frame)),
            "rings": self.list_rings(),
            "source": self.source_name,
            "unmatched_pattern_members": result.unmatched_members,
        }

    def add_transactions(self, records: list[dict[str, object]]) -> dict[str, object]:
        accepted = 0
        for record in records:
            missing = _REQUIRED - set(record)
            if missing:
                raise ValueError(f"Transaction missing {sorted(missing)}")
            tx_id = str(record.get("tx_id") or "")
            if tx_id and tx_id in self.seen:
                continue
            row = {
                "timestamp": record["timestamp"],
                "from_bank": record["from_bank"],
                "from_account": record["from_account"],
                "to_bank": record["to_bank"],
                "to_account": record["to_account"],
                "amount_received": record.get("amount_received", record["amount_paid"]),
                "receiving_currency": record.get("receiving_currency", record["payment_currency"]),
                "amount_paid": record["amount_paid"],
                "payment_currency": record["payment_currency"],
                "payment_format": record["payment_format"],
                "is_laundering": 0,
            }
            if tx_id:
                row["tx_id_hint"] = tx_id
            self.rows.append(row)
            accepted += 1
        if accepted == 0:
            return {"accepted": 0, "rings": [self.ring_payload(ring) for ring in self.rings.values()]}
        frame = self._canonical()
        scores = self._score(frame)
        for tx_id, score in zip(frame["tx_id"].astype(str), scores, strict=True):
            self.score_cache[tx_id] = float(score)
        scored = frame.copy()
        scored["score"] = scores
        fresh = assemble_rings(scored, threshold=self.threshold, support=self.support)
        self._upsert_rings(fresh)
        payloads = [self.ring_payload(ring) for ring in self.rings.values()]
        self._emit({"type": "rings", "rings": payloads})
        return {"accepted": accepted, "rings": payloads}

    def _canonical(self) -> pd.DataFrame:
        raw = pd.DataFrame(self.rows)
        # Drop the hint before ingest so it is not mistaken for a schema column.
        hints = raw["tx_id_hint"] if "tx_id_hint" in raw.columns else None
        ingested = ingest_frame(raw.drop(columns=["tx_id_hint"], errors="ignore")).frame
        if hints is not None:
            # ingest assigns tx ids from row order, which matches append order.
            for position, hint in enumerate(hints.tolist()):
                if hint:
                    ingested.loc[ingested["row_order"] == position, "tx_id"] = hint
        self.seen = set(ingested["tx_id"].astype(str))
        return ingested

    def _score(self, frame: pd.DataFrame) -> np.ndarray:
        features = asof_edge_features(frame)
        aligned = frame[["tx_id"]].merge(features, on="tx_id", how="left")
        rules = rule_frame(aligned)
        aligned_rules = frame[["tx_id"]].merge(rules, on="tx_id", how="left")
        rule_scores = aligned_rules["rule_score"].to_numpy(dtype=float)
        if self._booster is None and self._gnn is None:
            return rule_scores
        gbm = rule_scores
        if self._booster is not None:
            matrix = feature_matrix(aligned)
            gbm = self._booster.predict(matrix)
        gnn_scores = rule_scores.copy()
        if self._gnn is not None:
            gnn_scores = self._gnn_scores(frame)
        stacked = np.column_stack([rule_scores, gbm, gnn_scores])
        if self._stack is not None:
            return self._stack.predict_proba(stacked)[:, 1]
        if self._booster is not None and self._gnn is not None:
            return stacked.mean(axis=1)
        if self._booster is not None:
            return gbm
        return gnn_scores

    def _gnn_scores(self, frame: pd.DataFrame) -> np.ndarray:
        from mulesight.models.gnn import score_graphs
        from mulesight.models.sample import sample_neighborhoods

        graphs = sample_neighborhoods(frame)
        missing = [graph for graph in graphs if graph.tx_id not in self.gnn_cache]
        if missing:
            scored = score_graphs(self._gnn, missing)
            for graph, score in zip(missing, scored, strict=True):
                self.gnn_cache[graph.tx_id] = float(score)
        return np.array([self.gnn_cache.get(tx_id, 0.0) for tx_id in frame["tx_id"].astype(str)])

    def _upsert_rings(self, fresh: list[Ring]) -> None:
        stored = list(self.rings.values())
        for ring in fresh:
            match = None
            for previous in stored:
                overlap = ring.account_set() & previous.account_set()
                union = ring.account_set() | previous.account_set()
                if union and len(overlap) / len(union) >= 0.5:
                    match = previous
                    break
            ring_id = match.ring_id if match else _stable_id(ring.account_set())
            status = match.status if match else "open"
            ring.ring_id = ring_id
            ring.status = status
            self.rings[ring_id] = ring
            unknown = validate_narrative(ring.narrative, ring.account_set())
            if unknown:
                ring.narrative = f"{len(ring.members)} accounts. Typologies: {', '.join(ring.typologies)}."
        with self._connect() as conn:
            for ring in self.rings.values():
                conn.execute(
                    """
                    INSERT INTO rings (ring_id, score, status, payload, updated_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(ring_id) DO UPDATE SET
                        score=excluded.score,
                        status=excluded.status,
                        payload=excluded.payload,
                        updated_at=excluded.updated_at
                    """,
                    (ring.ring_id, ring.score, ring.status, json.dumps(self.ring_payload(ring)), _now()),
                )

    def list_rings(self, status: str | None = None, min_score: float | None = None) -> list[dict]:
        rings = list(self.rings.values())
        if status:
            rings = [ring for ring in rings if ring.status == status]
        if min_score is not None:
            rings = [ring for ring in rings if ring.score >= min_score]
        rings.sort(key=lambda ring: ring.score, reverse=True)
        return [self.ring_payload(ring) for ring in rings]

    def get_ring(self, ring_id: str) -> dict | None:
        ring = self.rings.get(ring_id)
        return None if ring is None else self.ring_payload(ring, with_edges=True)

    def explain(self, ring_id: str) -> dict | None:
        ring = self.rings.get(ring_id)
        if ring is None:
            return None
        return {
            "ring_id": ring.ring_id,
            "narrative": ring.narrative,
            "typologies": ring.typologies,
            "evidence_edge_ids": ring.evidence_edge_ids,
            "unknown_entities": validate_narrative(ring.narrative, ring.account_set()),
            "note": "Narrative is a template over the ring members. It is not a language-model draft.",
        }

    def _current_frame(self) -> pd.DataFrame:
        if self._held_frame is not None:
            return self._held_frame
        return self._canonical() if self.rows else pd.DataFrame()

    def neighborhood(self, node_id: str, hops: int = 2) -> dict:
        frame = self._current_frame()
        if frame.empty or node_id not in set(frame["from_node"]).union(frame["to_node"]):
            return {"node": node_id, "nodes": [], "edges": []}
        frontier = {node_id}
        seen = {node_id}
        for _ in range(max(1, hops)):
            touch = frame["from_node"].isin(frontier) | frame["to_node"].isin(frontier)
            nxt = set(frame.loc[touch, "from_node"]) | set(frame.loc[touch, "to_node"])
            frontier = nxt - seen
            seen |= nxt
        touch = frame["from_node"].isin(seen) & frame["to_node"].isin(seen)
        part = frame.loc[touch]
        scores = self.score_cache
        edges = [
            {
                "tx_id": str(row.tx_id),
                "from": str(row.from_node),
                "to": str(row.to_node),
                "ts": pd.Timestamp(row.ts).isoformat(),
                "amount_usd": float(row.amount_usd),
                "score": float(scores.get(str(row.tx_id), 0.0)),
            }
            for row in part.itertuples(index=False)
        ]
        return {"node": node_id, "nodes": sorted(seen), "edges": edges}

    def dispose(self, ring_id: str, action: str, notes: str) -> dict:
        if action not in {"confirm", "dismiss", "escalate"}:
            raise ValueError("action must be confirm, dismiss, or escalate")
        ring = self.rings.get(ring_id)
        if ring is None:
            raise KeyError(ring_id)
        ring.status = action
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO case_events (ring_id, action, notes, created_at) VALUES (?, ?, ?, ?)",
                (ring_id, action, notes, _now()),
            )
            conn.execute(
                "UPDATE rings SET status=?, payload=?, updated_at=? WHERE ring_id=?",
                (action, json.dumps(self.ring_payload(ring)), _now(), ring_id),
            )
        return self.ring_payload(ring)

    def audit(self, ring_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT action, notes, created_at FROM case_events WHERE ring_id=? ORDER BY id",
                (ring_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def drift(self) -> dict[str, float | int | None]:
        scores = list(self.score_cache.values())
        if len(scores) < 4:
            return {"n": len(scores), "early_mean": None, "late_mean": None, "shift": None}
        half = len(scores) // 2
        early = float(np.mean(scores[:half]))
        late = float(np.mean(scores[half:]))
        return {"n": len(scores), "early_mean": early, "late_mean": late, "shift": late - early}

    def ring_payload(self, ring: Ring, with_edges: bool = False) -> dict:
        payload = {
            "ring_id": ring.ring_id,
            "score": ring.score,
            "status": ring.status,
            "first_ts": pd.Timestamp(ring.first_ts).isoformat(),
            "last_ts": pd.Timestamp(ring.last_ts).isoformat(),
            "typologies": ring.typologies,
            "narrative": ring.narrative,
            "members": [
                {
                    "node": member.node,
                    "role": member.role,
                    "inflow": member.inflow,
                    "outflow": member.outflow,
                }
                for member in ring.members
            ],
            "edge_ids": ring.edge_ids,
            "evidence_edge_ids": ring.evidence_edge_ids,
        }
        if with_edges and (self.rows or self._held_frame is not None):
            frame = self._current_frame()
            part = frame.loc[frame["tx_id"].astype(str).isin(ring.edge_ids)]
            payload["edges"] = [
                {
                    "tx_id": str(row.tx_id),
                    "from": str(row.from_node),
                    "to": str(row.to_node),
                    "ts": pd.Timestamp(row.ts).isoformat(),
                    "amount_usd": float(row.amount_usd),
                    "score": float(self.score_cache.get(str(row.tx_id), 0.0)),
                }
                for row in part.itertuples(index=False)
            ]
        return payload


def _stable_id(accounts: set[str]) -> str:
    digest = hashlib.sha1(",".join(sorted(accounts)).encode()).hexdigest()[:10]
    return f"ring-{digest}"
