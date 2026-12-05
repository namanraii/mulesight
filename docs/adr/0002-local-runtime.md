# ADR 0002: Local runtime without a required cluster

## Status

Accepted, 21 Nov 2026.

## Context

The PRD names Postgres, Redis Streams, and Neo4j. A reviewer on a laptop has to open the console with one API process. Docker is available on this machine, and the compose file still starts those services, but the tests and the demo cannot depend on them being up.

## Decision

- The API stores rings and the append-only case log in SQLite. Table names match the PRD (`rings`, `case_events`).
- Scoring reads the in-memory window. Account neighborhoods are 2-hop queries over that window.
- Replay is an in-process batch loop. `POST /v1/demo` loads a scripted day.
- The temporal GNN is a GINe-style PyTorch module (edge MLP, reverse aggregation, ego ids, port numbers) on time-constrained neighborhoods. PyTorch Geometric is not required.
- The narrative is a template filled from ring members. A validator rejects any `bank|account` token that is not in the ring. The optional external language-model drafter from FR-15 is not called.
- Thresholds for reported metrics are chosen on the validation split. The test split is scored once.

## Consequences

- `make serve` works without `make up`.
- A deployment can still point at the compose services; the API does not speak to them yet.
- Published Multi-GNN numbers remain a reproduction target for IBM AMLworld. `make train` reports the synthetic corpus only.
