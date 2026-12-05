"""FastAPI surface for the investigator console."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from mulesight.api.workspace import Workspace


class TransactionIn(BaseModel):
    tx_id: str | None = None
    timestamp: str
    from_bank: str | int
    from_account: str
    to_bank: str | int
    to_account: str
    amount_paid: float
    payment_currency: str = "US Dollar"
    amount_received: float | None = None
    receiving_currency: str | None = None
    payment_format: str = "ACH"


class BatchIn(BaseModel):
    transactions: list[TransactionIn]


class DispositionIn(BaseModel):
    action: str
    notes: str = ""


def create_app(db_path: Path, artifact_dir: Path | None = None) -> FastAPI:
    workspace = Workspace(db_path, artifact_dir)
    app = FastAPI(title="MuleSight", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    sockets: list[WebSocket] = []

    def broadcast(payload: dict) -> None:
        dead: list[WebSocket] = []
        for socket in sockets:
            try:
                # Starlette rejects sync send; the listener records and the socket loop pulls.
                socket._mulesight_pending.append(payload)  # type: ignore[attr-defined]
            except Exception:
                dead.append(socket)
        for socket in dead:
            if socket in sockets:
                sockets.remove(socket)

    workspace.subscribe(broadcast)
    app.state.workspace = workspace

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "models": workspace.model_status()}

    @app.post("/v1/demo")
    def demo() -> dict:
        return workspace.load_demo()

    @app.post("/v1/sources/ibm")
    def ibm_source() -> dict:
        path = Path(os.environ.get("MULESIGHT_IBM_PATTERNS", "data/raw/ibm/HI-Small_Patterns.txt"))
        try:
            return workspace.load_ibm_patterns(path)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=404,
                detail=f"IBM pattern file is not on disk: {exc}",
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/v1/transactions:batch")
    def batch(body: BatchIn) -> dict:
        try:
            return workspace.add_transactions([item.model_dump() for item in body.transactions])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v1/rings")
    def rings(status: str | None = None, min_score: float | None = None) -> dict:
        return {"rings": workspace.list_rings(status=status, min_score=min_score)}

    @app.get("/v1/rings/{ring_id}")
    def ring_detail(ring_id: str) -> dict:
        payload = workspace.get_ring(ring_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="Unknown ring")
        return payload

    @app.get("/v1/rings/{ring_id}/explanation")
    def explanation(ring_id: str) -> dict:
        payload = workspace.explain(ring_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="Unknown ring")
        return payload

    @app.get("/v1/rings/{ring_id}/report")
    def report(ring_id: str) -> dict:
        payload = workspace.get_ring(ring_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="Unknown ring")
        lines = [
            f"# Case {payload['ring_id']}",
            "",
            payload["narrative"],
            "",
            f"Score: {payload['score']:.3f}",
            f"Status: {payload['status']}",
            f"Typologies: {', '.join(payload['typologies']) or 'none'}",
            "",
            "| Account | Role | Inflow | Outflow |",
            "| --- | --- | ---: | ---: |",
        ]
        for member in payload["members"]:
            lines.append(
                f"| {member['node']} | {member['role']} | {member['inflow']:.0f} | {member['outflow']:.0f} |"
            )
        return {"markdown": "\n".join(lines) + "\n"}

    @app.get("/v1/accounts/{account_id}/neighborhood")
    def neighborhood(account_id: str, hops: int = 2) -> dict:
        return workspace.neighborhood(account_id, hops=hops)

    @app.post("/v1/rings/{ring_id}/disposition")
    def disposition(ring_id: str, body: DispositionIn) -> dict:
        try:
            return workspace.dispose(ring_id, body.action, body.notes)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Unknown ring") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/v1/rings/{ring_id}/audit")
    def audit(ring_id: str) -> dict:
        return {"events": workspace.audit(ring_id)}

    @app.get("/v1/models")
    def models() -> dict:
        return workspace.model_status()

    @app.post("/v1/models/{model_id}:activate")
    def activate(model_id: str) -> dict:
        if model_id == "rules":
            workspace._stack = None
            workspace.threshold = 0.5
        elif model_id == "stack":
            workspace._load_models()
        else:
            raise HTTPException(status_code=404, detail="Unknown model")
        return workspace.model_status()

    @app.get("/v1/metrics/drift")
    def drift() -> dict:
        return workspace.drift()

    @app.websocket("/v1/stream/alerts")
    async def alerts(socket: WebSocket) -> None:
        await socket.accept()
        socket._mulesight_pending = []  # type: ignore[attr-defined]
        sockets.append(socket)
        try:
            while True:
                pending = socket._mulesight_pending  # type: ignore[attr-defined]
                while pending:
                    await socket.send_json(pending.pop(0))
                await socket.receive_text()
        except WebSocketDisconnect:
            if socket in sockets:
                sockets.remove(socket)

    return app
