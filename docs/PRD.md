# MuleSight: PRD and Implementation Plan

*Money mule ring detection with temporal graph neural networks. Draft v1, 21 Nov 2026. "MuleSight" is a working name.*

## 1. Overview

**Problem.** Money mules move illicit funds through ordinary-looking accounts. Each individual transaction looks normal, so per-transaction rules and models miss the scheme. The signal lives in structure and timing across many accounts: who pays whom, in what order, how fast, and with what amounts.

**Product.** MuleSight ingests a stream of transactions, maintains a temporal directed multigraph, scores every transaction and account with a temporal GNN, assembles suspicious activity into **rings** (connected laundering structures with account roles), and presents each ring to an investigator with evidence, explanations and a case workflow.

**Positioning.** A research-grade, production-shaped portfolio system built on synthetic data only. It is not a compliance product and makes no claims of regulatory fitness.

**Design principles**

1. **The ring is the unit of output**, not the transaction. Analysts investigate schemes.
2. **Temporal correctness beats leaderboard scores.** No leakage from the future, ever, in splits, features or neighbor sampling.
3. **Baselines first.** Every claim about the GNN is measured against a tuned gradient-boosted baseline and a rules baseline.
4. **Graph-native end to end**: graph in storage, graph in the model, graph in the UI.
5. **Honest evaluation**: multiple seeds, per-typology recall, ablations, failure analysis.
6. **Reproducible on a laptop plus a free Colab GPU.**

## 2. Goals, Non-Goals and Success Metrics

**Goals**

- G1. Detect laundering transactions and accounts using graph structure and time, and beat strong non-graph baselines.
- G2. Recover whole rings with account roles, not just isolated flagged edges.
- G3. Run a streaming replay where scores and alerts update in near real time.
- G4. Give investigators explanations they can act on (evidence subgraph, typology match, flow trace).
- G5. Ship with rigorous evaluation, a model card, tests, CI and a public demo.

**Non-goals**

- Real bank data, PII, KYC/sanctions screening, SAR filing, or bank-scale throughput.
- Claims that results transfer to real institutions. Synthetic data is a stated limitation.

**Success metrics** (targets are initial hypotheses; finalize after the Week 2 baselines)

| Area | Metric | Target |
| --- | --- | --- |
| Edge detection | Minority-class F1 and PR-AUC on temporal test split | Beat tuned LightGBM across 3+ seeds with a stated confidence interval |
| Reproduction | Published Multi-GNN style baseline on the same data | Within about 3 F1 points before any claimed improvement |
| Ring recovery | Share of ground-truth rings recovered with Jaccard of 0.5 or more | 70% or more (stretch) |
| Ring precision | Share of reported rings that overlap a true ring | Report; track against a baseline of connected components |
| Analyst efficiency | Precision@K and recall@K for a K-per-day review budget | Report curves for K = 25, 50, 100 |
| Latency | p95 scoring time per micro-batch of 100 transactions, CPU | Under 500 ms |
| Throughput | Replay throughput on an M2 laptop | 500 transactions per second or more |
| Robustness | Recall drop under evasion simulations (deeper layering, time spreading) | Report degradation per typology |
| Engineering | Test coverage on core packages, CI green, one-command local start | 80% or more core, `make up` works |

## 3. Users and Use Cases

- **Fraud/AML analyst (primary).** Works a daily alert queue, wants rings ranked by risk with evidence.
- **ML reviewer or recruiter (secondary).** Opens the repo and demo, wants to see rigor, clean design and honest numbers in under five minutes.
- **Engineer (tertiary).** Wants clear APIs, reproducible training and a clean extension path.

**Core stories**

- As an analyst I see a ranked queue of rings with risk score, size, total value, span and matched typology.
- As an analyst I open a ring and see its graph over time, the money flow, the roles of each account and why it was flagged.
- As an analyst I open any account and see its 2-hop neighborhood, flow-through behavior and prior alerts.
- As an analyst I mark a ring confirmed, dismissed or needs more info, and the system records it.
- As an ML reviewer I reproduce results with documented commands and compare models on the same splits.

## 4. Data Strategy

**4.1 Sources**

- **Primary: IBM synthetic AML transaction datasets (AMLworld).** Directed transfers between accounts with timestamp, banks, accounts, amounts, currencies, payment format and a laundering label. They come in High-Illicit and Low-Illicit variants at Small, Medium and Large scales, and include a file listing the laundering patterns, which gives ring-level ground truth. Verify availability and license before starting; use Small for development and Medium for final results.
- **Secondary: own simulator** (section 4.4) for controlled experiments, hard negatives and evasion tests that the fixed dataset cannot provide.
- **Optional cross-domain check:** a public Bitcoin transaction dataset such as Elliptic, only to show the pipeline generalizes structurally.

**4.2 Ingestion and normalization**

- Raw CSV to typed Parquet with a schema contract, validated with Pandera or Great Expectations style checks.
- Convert all amounts to a base currency with a fixed rate table. Keep the original currency as a feature.
- Map account identifiers to integer node IDs; keep a bank-account composite key.
- Sort strictly by timestamp with deterministic tie-breaking.

**4.3 Splits and leakage control (non-negotiable)**

- **Temporal split** by time, roughly 60/20/20 for train, validation and test.
- Assign each laundering pattern to a split by its **first transaction time**, so a ring never straddles a boundary in a way that leaks structure into training.
- All windowed features use **as-of semantics**: a feature for a transaction at time *t* only sees events with timestamp strictly before *t*.
- GNN neighbor sampling is **time-constrained** (only edges at or before the target edge time).
- A dedicated test suite injects a known future event and asserts that no feature or sample can see it.

**4.4 Simulator specification**

- *Benign background:* community-structured, preferential-attachment traffic with realistic **hard negatives** that look like laundering but are legitimate: payroll (legit fan-out), merchants (legit fan-in), rent and subscriptions (regular cycles), family transfers, shared business accounts.
- *Planted rings:* parameterized typologies from section 5 with controllable size, depth, timing and amounts, plus noise transactions mixed in.
- *Enrichment (optional):* synthetic device, IP and account-age attributes to test whether side-information helps beyond pure structure.
- *Evasion knobs:* layering depth, amount splitting below thresholds, time dispersion, adding decoy hops.
- Every ring is stored with ground truth: member accounts, member transactions, roles, typology.

**4.5 Data quality tests**

Schema validity, no duplicate transactions, monotonic time, label sanity, illicit ratio per split, account-degree distributions and a check that no label-derived column leaks into features.

## 5. Laundering Typologies (Ground Truth Vocabulary)

| Typology | Structure | Signature | Main detection signals |
| --- | --- | --- | --- |
| Fan-out | One source to many accounts | Burst of outgoing transfers of similar size | Out-degree spike in a short window, amount homogeneity |
| Fan-in | Many accounts to one collector | Burst of incoming transfers | In-degree spike, many first-time counterparties |
| Scatter-gather | Source fans out, funds reconverge on a sink | Diamond shape | Short paths from one node to another through many intermediates |
| Gather-scatter | Many to one hub, then hub to many | Hourglass shape | Hub with high in and out degree and near-equal flow |
| Cycle | Funds return to origin | Closed time-ordered loop | Time-respecting cycles of bounded length |
| Stack / layering chain | Long path through mule accounts | Linear chain of pass-throughs | Pass-through ratio near 1 with short dwell time |
| Bipartite | Group A pays group B densely | Dense two-sided block | Dense bipartite subgraph with similar amounts |
| Rapid pass-through | Account receives then forwards almost all | Dwell time in minutes | Inflow to outflow ratio near 1, low retained balance |

## 6. Functional Requirements

Priority key: **M** must, **S** should, **C** could.

| ID | Requirement | Priority |
| --- | --- | --- |
| FR-1 | Ingest transactions from file and from a streaming replay (configurable speed-up) | M |
| FR-2 | Maintain a temporal directed multigraph with rolling window and full history in cold storage | M |
| FR-3 | Score each incoming transaction with the best model within the latency budget | M |
| FR-4 | Compute account-level risk from edge scores and structural features | M |
| FR-5 | Assemble suspicious edges into rings with a ring score, member accounts, roles and typology tags | M |
| FR-6 | Alert queue ranked by ring risk with filters (time, size, value, typology, status) | M |
| FR-7 | Ring detail view: interactive graph, timeline, flow trace, evidence panel | M |
| FR-8 | Account 360 view with 2-hop neighborhood and behavior timeline | M |
| FR-9 | Case disposition (confirm, dismiss, escalate) with notes, stored with an audit trail | M |
| FR-10 | Explanations: top contributing edges and accounts plus the matched typology template | M |
| FR-11 | Model registry with versioned artifacts; hot-swap model without downtime | S |
| FR-12 | Calibrated probabilities and a configurable operating point (top-K per day or precision target) | S |
| FR-13 | Model monitoring: score drift, alert volume, label-delayed performance on replay | S |
| FR-14 | Evasion simulator accessible from CLI to stress-test the deployed model | S |
| FR-15 | Optional investigator narrative agent that drafts a case summary grounded only in structured evidence | C |
| FR-16 | Export a ring as a case report (PDF or Markdown) | C |

## 7. ML Design

**7.1 Tasks**

- **T1, edge classification (primary):** is this transaction part of a laundering scheme?
- **T2, account risk:** aggregate edge evidence and structure into an account score.
- **T3, ring assembly:** group flagged activity into coherent schemes (post-hoc, mostly non-learned so it stays explainable).
- **T4, explanation:** justify each ring.

**7.2 Features**

- *Edge:* log amount, currency, payment format, same-bank flag, hour of day, time since sender's previous transaction, time since receiver's previous incoming transaction, amount relative to sender's and receiver's historical medians.
- *Node (as-of):* in and out degree in windows (1h, 24h, 7d), unique counterparties, first-seen counterparty share, inflow/outflow ratio, retained-balance proxy, dwell time statistics, account age in the dataset.
- *Structural and motif (as-of, bounded):* participation in time-respecting 2, 3 and 4-cycles, number of 2-hop pass-through paths, local clustering, PageRank on the recent window, k-core number.

**7.3 Models**

| Model | Description | Role |
| --- | --- | --- |
| A. Rules | Threshold detectors for each typology on windowed features and bounded motif search | Interpretable floor |
| B. LightGBM | Edge features plus engineered neighborhood aggregates, Optuna-tuned | The baseline the GNN must beat |
| C. Temporal GNN | PyTorch Geometric GINe or PNA message passing on the directed multigraph with edge-feature updates, **reverse message passing**, **ego IDs** and **port numbering** (the known fixes that make GNNs expressive enough for directed multigraph laundering patterns), 2 to 3 layers | Primary model |
| D. Stack | Calibrated blend of C's edge logit, B's score and rule evidence via logistic regression or isotonic calibration on validation | Production scorer |
| E. TGN-style memory model (stretch) | Time-encoded node memory, included as a research comparison | Optional |

**7.4 Training**

- Time-constrained neighbor sampling with PyG `LinkNeighborLoader` and a time attribute; fanout like \[20, 10\] to bound cost.
- Loss: class-weighted cross-entropy or focal loss. Tune the decision threshold on validation PR curves, never on test.
- AdamW, cosine schedule, early stopping on validation PR-AUC, gradient clipping.
- Five seeds for headline numbers; report mean and standard deviation.
- Light hyperparameter search (Optuna) with a fixed trial budget, identical for baseline B and model C so the comparison is fair.
- Tracking with MLflow or Weights & Biases: config, git SHA, data version hash, metrics, artifacts.
- Compute: develop on Small with CPU on the laptop; train on a Colab or Kaggle GPU; run Medium for final numbers. Inference is CPU only.

**7.5 Ring assembly algorithm**

1. Take edges with calibrated score above the operating threshold within a rolling window.
2. Expand each by 1 to 2 hops, admitting neighbor edges whose score exceeds a lower "support" threshold.
3. Build a candidate subgraph; split with Leiden community detection when it is too large or weakly connected.
4. Run **typology matchers** on each candidate (cycle, fan-in, fan-out, scatter-gather and so on) and tag matches.
5. Assign **roles** from flow structure: *source* (net outflow, no inflow), *collector* (high in-degree), *mule* (pass-through ratio near 1), *cash-out* (net inflow, terminates).
6. Compute ring score from mean and max edge score, flow conservation through the structure, temporal compactness and typology evidence, then calibrate on validation.
7. Merge with an existing open ring when member overlap exceeds a threshold, so rings grow over time instead of re-alerting.

**7.6 Explainability**

- Evidence subgraph: highest-scoring edges and the minimal connected structure that carries most of the ring score.
- GNNExplainer or PGExplainer edge masks for the top edges, with sanity checks (fidelity and sparsity) so explanations are not decorative.
- Typology template match shown as a sentence plus overlay on the graph ("7 accounts received similar amounts within 2 hours and forwarded 96% onward to account X").
- Flow trace: Sankey-style view of money entering and leaving the ring.

**7.7 Operating point**

Choose threshold by analyst capacity (top-K rings per day) as the primary mode, with a precision-target mode as an alternative. Show the trade-off curve in the UI.

**7.8 Optional investigator agent (FR-15)**

A small, separate service (Claude API) receives only the structured ring evidence JSON and returns a draft case summary. It never scores or changes alerts, it cites account IDs and numbers only from the evidence, and a validator rejects any summary that mentions an entity not in the payload. This keeps the LLM in a narrow, auditable role.

## 8. System Architecture

```
 Replay / Ingest API ──► Redis Streams ──► Stream Processor (Python worker)
                                              │  as-of feature computation
                                              │  window graph update
                                              ▼
                         ┌──────────── Scoring Service (FastAPI) ────────────┐
                         │  load model registry artifact                     │
                         │  fetch k-hop temporal subgraph from window store  │
                         │  GNN + LightGBM + rules ─► calibrated stack       │
                         └──────────────┬────────────────────────────────────┘
                                        ▼
                              Ring Assembler worker
                                        │
                 ┌──────────────────────┼───────────────────────┐
                 ▼                      ▼                       ▼
             Neo4j (window +        PostgreSQL              Object store
             flagged subgraphs,     (alerts, rings,         (Parquet history,
             investigation queries) cases, audit, runs)     model artifacts)
                 ▲                      ▲
                 └──────── API Gateway (FastAPI, REST + WebSocket) ◄── React/Vite/TS Console

 Offline: Parquet ─► feature build ─► PyG training (Colab GPU) ─► MLflow ─► registry
```

**Key architectural decisions**

| Decision | Choice | Rationale |
| --- | --- | --- |
| Where the full graph lives | Parquet and in-memory PyG for training; Neo4j only for the rolling window and flagged subgraphs | The full dataset exceeds free-tier Neo4j limits and graph DBs are not built for bulk GNN training; this keeps each tool in its strength |
| Why Neo4j at all | Interactive path, cycle and neighborhood queries for investigators, plus Graph Data Science for Leiden, WCC and PageRank | Cypher makes investigation queries natural and demonstrates graph-database skill |
| Event bus | Redis Streams | Gives consumer groups, replay and back-pressure without the weight of Kafka on a laptop; the interface is abstracted so Kafka can replace it |
| Online inference | Score from a bounded, time-constrained k-hop subgraph held in an in-memory window cache, with Neo4j as durable store | Keeps p95 latency low and the scoring path independent of database round trips |
| Model serving | PyTorch CPU inference behind FastAPI; artifacts versioned in a registry with checksum | Simple, debuggable, hot-swappable |
| Operational store | PostgreSQL | Alerts, cases and audit need transactions and relational integrity |
| Frontend graph rendering | Sigma.js with graphology (WebGL) | Stays smooth with thousands of nodes where SVG libraries bog down |
| Deployment | Docker Compose locally; Render for the backend and Vercel for the frontend; Neo4j Aura Free holding a curated demo subgraph | Matches a free-tier-friendly path with a live demo URL |

## 9. Data Model and API

**Neo4j schema**

- `(:Account {id, bank, first_seen, risk, risk_updated_at})`
- `[:TRANSFER {tx_id, ts, amount_usd, currency, format, score, label_hidden}]` (ground-truth labels are not stored in the demo database)
- `(:Ring {id, score, status, first_ts, last_ts, typologies})` with `[:MEMBER_OF {role}]` from accounts
- Indexes on `Account.id`, `TRANSFER.ts`, `Ring.score`; constraints on unique IDs.

**PostgreSQL tables**

`transactions_scored`, `alerts`, `rings`, `ring_members`, `cases`, `case_events` (append-only audit), `model_runs`, `model_artifacts`, `drift_snapshots`.

**REST and WebSocket**

| Endpoint | Purpose |
| --- | --- |
| `POST /v1/transactions:batch` | Ingest and score a micro-batch |
| `GET /v1/rings?status=&min_score=&since=` | Ranked queue |
| `GET /v1/rings/{id}` | Ring detail with members, roles, evidence, typologies |
| `GET /v1/rings/{id}/explanation` | Edge masks, template match, flow trace |
| `GET /v1/accounts/{id}/neighborhood?hops=2&asof=` | Account 360 subgraph |
| `POST /v1/rings/{id}/disposition` | Confirm, dismiss, escalate with notes |
| `GET /v1/models` and `POST /v1/models/{id}:activate` | Registry and hot-swap |
| `GET /v1/metrics/drift` | Monitoring |
| `WS /v1/stream/alerts` | Live alert feed |

OpenAPI is auto-generated; request and response schemas are Pydantic models shared with the frontend via generated TypeScript types.

## 10. Investigator Console UX

- **Live queue:** ranked rings, sortable and filterable, with a sparkline of ring activity and a status chip. New alerts animate in through the WebSocket.
- **Ring detail:** force-directed or layered graph with a **time scrubber** to replay how the ring formed; node color by role, edge width by amount; side panel with score breakdown, typology tags and plain-language evidence.
- **Flow trace:** money in, through and out of the ring, with dwell time per hop.
- **Account 360:** neighborhood graph, behavior timeline, prior rings, counterparties.
- **Disposition bar:** confirm, dismiss, escalate, notes; every action logged.
- **Model monitor:** score distribution, alert volume per day, drift indicators, current model version and operating point curve.
- **Accessibility and polish:** keyboard navigation, colorblind-safe palette, dark mode, responsive layout.

## 11. Non-Functional Requirements

- **Performance:** p95 under 500 ms per 100-transaction micro-batch on CPU; ring assembly refresh under 2 seconds on the window.
- **Reliability:** idempotent ingestion by `tx_id`; consumer-group restarts resume without loss; graceful degradation to rules plus LightGBM if the GNN artifact fails to load.
- **Reproducibility:** pinned dependencies, seeded runs, data version hash, one-command pipeline (`make data train eval`).
- **Security and privacy:** synthetic data only, no PII; secrets in environment variables; role-based access with at least analyst and admin; append-only audit log.
- **Observability:** structured logs, request IDs, Prometheus-style metrics, and a health endpoint per service.
- **Testing:** unit tests, property tests for graph invariants, leakage tests, API contract tests, a small end-to-end replay test in CI.
- **Responsible use:** model card with intended use, data limits, failure modes and false-positive harm discussion; no protected attributes used as features; clear statement that flagged accounts need human review before any action.

## 12. Evaluation Plan

**Metrics.** PR-AUC, minority-class F1, recall at fixed precision, precision@K and recall@K per day, ring recovery at Jaccard 0.5 and 0.8, ring precision, **time-to-detect** (how many transactions into a ring before it is flagged), calibration error (ECE), latency and throughput.

**Protocol.** Temporal test split only; threshold set on validation; five seeds; paired bootstrap or similar for confidence intervals; identical tuning budget for all learned models.

**Ablations.**

- Remove reverse message passing, ego IDs, port numbering, edge-feature updates, temporal sampling, one at a time.
- GNN only vs LightGBM only vs stack.
- With and without structural motif features.
- Effect of depth (1, 2, 3 layers) and fanout.

**Generalization.** Train on High-Illicit, test on Low-Illicit and the reverse; train on Small, test on Medium; simulator typologies unseen in training.

**Robustness.** Evasion sweeps: layering depth, amount splitting, time dispersion, decoy hops. Report recall per typology as parameters grow.

**Error analysis.** Review false positives (which hard negatives fool the model, such as payroll and merchants) and false negatives (which typologies and shapes), and feed findings into the next iteration. Publish this honestly in the write-up.

## 13. Implementation Plan (10 Weeks)

Each phase has exit criteria; do not advance without meeting them.

| Week | Focus | Deliverables | Exit criteria |
| --- | --- | --- | --- |
| 1 | Foundations and data | Repo, CI, Docker Compose, ingestion to Parquet, EDA notebook, temporal splits, leakage tests | Leakage tests pass; split stats documented |
| 2 | Baselines and harness | Rules detectors, LightGBM with as-of features, evaluation harness with all metrics, MLflow wiring | Baseline numbers reproducible with one command |
| 3 | GNN v1 | PyG GINe edge classifier, temporal neighbor sampling, Colab training notebook | Runs end to end on Small; roughly matches published reference range |
| 4 | GNN v2 | Reverse message passing, ego IDs, port numbering, tuning, five-seed runs, ablation table | Statistically clear comparison against LightGBM |
| 5 | Rings | Ring assembler, typology matchers, roles, ring-level metrics, simulator v1 with hard negatives | Ring recovery reported on dataset and simulator |
| 6 | Systems core | Neo4j loading, Postgres schema, FastAPI services, Redis replay, scoring service | **Checkpoint: minimum impressive version** (stream in, rings out, via API) |
| 7 | Console | React console: queue, ring detail with time scrubber, account 360 | Full analyst flow works against live replay |
| 8 | Explainability and cases | Edge-mask explanations with sanity checks, typology narratives, calibration, case dispositions and audit log | Explanations validated; cases persisted |
| 9 | Hardening | Medium-scale run, evasion sweeps, performance tuning, drift monitor, optional LLM narrative (FR-15) | Latency and throughput targets met or documented |
| 10 | Ship | Deployment, model card, README with architecture diagram, demo video, write-up | Public demo works from a clean browser; docs reproduce results |

**Cut lines if time is tight (in this order):** FR-15 narrative agent, TGN stretch model, Medium-scale run, cross-domain check, PDF export. Never cut: leakage tests, baselines, ablations, ring assembly, honest evaluation.

**Parallel tracks:** while GNN training runs on Colab in Weeks 3 to 4, build the Postgres schema and API skeleton locally. Keep each week's work demoable.

## 14. Repository and Engineering Practices

```
mulesight/
  data/            # raw (gitignored), parquet, splits metadata
  packages/
    core/          # schemas, as-of feature library, graph utils
    models/        # rules, lightgbm, gnn, stack, calibration
    rings/         # assembler, typology matchers, roles
    sim/           # simulator and evasion knobs
    eval/          # metrics, protocols, ablation runner
  services/
    ingest/ scoring/ assembler/ api/
  web/             # React, Vite, TypeScript, Sigma.js
  notebooks/       # EDA and Colab training
  infra/           # docker-compose, Render and Vercel config, Neo4j init
  docs/            # ADRs, model card, evaluation report
  Makefile  pyproject.toml  .github/workflows/
```

- Typed Python (mypy or pyright), ruff, pre-commit; TypeScript strict mode.
- Architecture decision records for each row of the decisions table.
- Conventional commits, small PRs even when solo, CI running lint, unit, leakage and replay smoke tests.
- Config via Hydra or Pydantic settings; every run logs git SHA and data hash.

## 15. Risks and Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| GPU access limited (M2 laptop, free Colab quotas) | Slow iteration | Develop on Small with CPU; checkpoint often; train in short Colab sessions; keep models modest |
| Data leakage creating inflated scores | Invalid claims | Leakage test suite, as-of features, time-constrained sampling, pattern-start split assignment |
| Synthetic data oversimplifies reality | Overclaiming | Simulator with hard negatives, evasion sweeps, explicit limitations in the model card |
| GNN fails to beat LightGBM | Weak headline | Report honestly; use the stack, per-typology gains and ring-level results as the contribution; ablations explain why |
| Neo4j free-tier size limits | Demo cannot hold the full data | Window plus flagged subgraph design; curated demo subgraph on Aura |
| Scope creep | Unfinished project | Week 6 minimum-impressive checkpoint and explicit cut lines |
| Explanations that look plausible but are unfaithful | Misleading investigators | Fidelity and sparsity checks, typology templates as grounded fallback |
| LLM hallucination in narrative | Wrong case facts | Evidence-only input, entity validator, optional and clearly labeled as a draft |

## 16. Portfolio and Launch Deliverables

- **Repo** with architecture diagram, one-command quickstart, results tables and ablations.
- **Live demo** with a guided scenario (a cycle ring forming in real time).
- **90-second demo video** and a **technical write-up** covering the leakage story, baselines, ablations and failure analysis.
- **Model card** and **evaluation report** (PDF or Markdown).
- **Resume bullets** written only after final numbers exist, in the form: "Built a temporal GNN fraud-ring detector on a directed transaction multigraph, improving minority-class F1 from X to Y over a tuned LightGBM baseline and recovering Z% of planted rings; deployed a streaming FastAPI, Neo4j and React system with p95 latency under N ms."

## 17. Assumptions and Open Decisions

- Dataset availability and license are verified in Week 1; if unavailable, the simulator becomes the primary source and the plan holds.
- Reference numbers for the published baseline are looked up and recorded in Week 1 so the reproduction target is concrete.
- Open: MLflow vs Weights & Biases; Redis Streams vs a lighter in-process queue for the hosted demo; whether to include the TGN stretch model; whether to build the narrative agent. Decide at the end of Week 5 based on schedule.
- Targets in section 2 are revisited after the Week 2 baselines and again after Week 4.
