# MuleSight

MuleSight is a research desk for money-mule rings on synthetic payment data. It keeps a transaction graph in time order, scores each hop from earlier events only, groups the high-scoring hops into a ring, and puts that ring in front of a person.

A score is a place in a queue. It is not a finding, a case decision, or a statement about a real customer. The system does not screen live accounts and it does not file reports.

## What you can open

| Surface | What it shows |
| --- | --- |
| Landing page | What the desk is, then a handoff into the working console |
| Investigator desk | Ranked rings, a time-scrubbable graph, hop list, and confirm / dismiss / escalate |
| IBM HI-Small | 3,209 labeled laundering transfers in 370 rings from the public IBM pattern file |
| Scripted day | 17 hand-written transfers used to check the desk without a download |
| Training report | Rules, LightGBM, a temporal graph network, and a stack, on a generated corpus |

The IBM view is the dataset's own labels, ranked by how much money moves through the ring. Those scores are not the output of the trained stack. The trained stack was fit on a separate generated corpus and has not been refit on the 5 million-row IBM file.

## Architecture

```mermaid
flowchart LR
  subgraph sources [Sources]
    patterns[IBM HI-Small patterns]
    script[Scripted day]
    corpus[Generated corpus]
  end

  subgraph core [Core]
    ingest[Ingest and schema]
    split[Pattern-safe temporal split]
    features[As-of features]
  end

  subgraph learn [Scoring]
    rules[Rules]
    gbm[LightGBM]
    gnn[Temporal GINe]
    stack[Validation stack]
  end

  rings[Ring assembler]
  api[FastAPI and SQLite audit]
  desk[Investigator desk]

  patterns --> ingest
  script --> api
  corpus --> ingest
  ingest --> split --> features
  features --> rules
  features --> gbm
  features --> gnn
  rules --> stack
  gbm --> stack
  gnn --> stack
  stack --> rings
  patterns --> rings
  rings --> api --> desk
```

A transfer at time `t` is visible to a later transfer only when it is strictly earlier in causal order: an earlier timestamp, or the same timestamp and a smaller source-file row number. Labels never enter the feature frame. A laundering pattern is assigned to the split of its first transfer, so a ring cannot train the model on its own later hops.

The local API keeps the window in memory and writes dispositions to SQLite. Postgres, Redis, and Neo4j are described in `infra/docker-compose.yml` for a later deployment. The desk does not require them.

```mermaid
sequenceDiagram
  participant Analyst
  participant Desk
  participant API
  participant Models
  participant Store

  Analyst->>Desk: Open IBM HI-Small or the scripted day
  Desk->>API: POST /v1/sources/ibm or /v1/demo
  API->>Models: Score hops from earlier events
  API->>API: Assemble rings and assign roles
  API-->>Desk: Ranked queue
  Analyst->>Desk: Scrub time, open an account, write a note
  Desk->>API: POST /v1/rings/{id}/disposition
  API->>Store: Append the case event
```

## Repository layout

| Path | Role |
| --- | --- |
| `src/mulesight/core` | Schema, fixed FX table, IBM ingestion, pattern parser, temporal splits, as-of features |
| `src/mulesight/sim` | Development world and the larger training corpus |
| `src/mulesight/models` | Rules, LightGBM, time-constrained neighborhoods, temporal GINe, training |
| `src/mulesight/rings` | Connected rings, typology tags, roles, narrative check |
| `src/mulesight/api` | FastAPI, scripted day, IBM labeled-ring loader, SQLite audit |
| `src/mulesight/eval` | PR-AUC, minority F1, precision at K, ring Jaccard |
| `web` | Landing page and investigator desk |
| `docs` | Requirements, decisions, model card, evaluation |
| `infra/docker-compose.yml` | Optional Postgres, Redis, and Neo4j |
| `notebooks/01_week1_eda.ipynb` | Walkthrough of the temporal split |

## Run the desk

Requirements: Python 3.12 and Node 20 or newer.

```bash
make install
make serve
```

In a second shell:

```bash
cd web
npm install
npm run dev
```

Open http://127.0.0.1:5173.

- **Open IBM HI-Small** loads the labeled rings. The pattern file must already be at `data/raw/ibm/HI-Small_Patterns.txt`.
- **Watch the scripted day** loads 17 synthetic transfers, including a payroll burst that is not laundering.
- **Enter an empty desk** opens the console against whatever the API currently holds.

On the desk, `j` and `k` move through the queue, Enter is not required because the selected ring stays open, `m` opens the model monitor, Escape closes a drawer, and `/` focuses search. The MuleSight mark returns to the landing page.

`OMP_NUM_THREADS=1` is set when the graph network is imported. On this machine, PyTorch's default thread pool deadlocks if that variable is left unset.

## Data

MuleSight does not accept files from a real institution. Two synthetic sources are supported.

### IBM AMLworld

The benchmark is Erik Altman et al., "Realistic Synthetic Financial Transactions for Anti-Money Laundering Models" (NeurIPS 2023, [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)).

- Files used here: `HI-Small_Trans.csv` (about 5.1 million transfers) and `HI-Small_Patterns.txt`
- License: [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Those files are not in this repository.
- Local copy used for the desk: [OsamaMIT/IBM-AML-HI-Small](https://huggingface.co/datasets/OsamaMIT/IBM-AML-HI-Small), which republishes the same HI-Small release
- Original distribution: [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)

```bash
mkdir -p data/raw/ibm
# Place HI-Small_Trans.csv and HI-Small_Patterns.txt in that directory, then:
.venv/bin/mulesight ingest \
  --csv data/raw/ibm/HI-Small_Trans.csv \
  --patterns data/raw/ibm/HI-Small_Patterns.txt \
  --out data/parquet/hi-small
.venv/bin/mulesight split \
  --parquet data/parquet/hi-small/transactions.parquet \
  --out data/splits/hi-small
```

`POST /v1/sources/ibm` reads the pattern file only. It builds one ring per labeled laundering attempt. The queue currently contains 370 rings and 3,209 transfers from that file. Ordinary transfers stay in the CSV.

Bank identifiers are compared with leading zeros removed, because the pattern file zero-pads them and the transaction file does not. Amounts are converted with a fixed USD table in `src/mulesight/core/fx.py`. The table is a research constant so two machines agree. It is not a market feed.

### Generated corpus

`mulesight simulate` writes a small IBM-shaped world for tests. `simulate_corpus` writes the training world: benign transfers, payroll and merchant hard negatives, and short rings of six typologies. Benchmarks are not quoted from either world as if they were IBM AMLworld.

## Models

The training entry point is `mulesight train`. It fits four scorers on one generated corpus and chooses every decision threshold on the validation split.

| Model | What it uses |
| --- | --- |
| Rules | Recent degree, amount similarity, pass-through, and a bounded cycle flag |
| LightGBM | The same as-of feature vector |
| Temporal GINe | Two message-passing layers on a time-constrained neighborhood, with reverse edges, ego marks on the endpoints, and port numbers |
| Stack | Logistic regression on the three validation scores, then applied to test |

The graph network is plain PyTorch. PyTorch Geometric is not required. Neighbor edges are strictly earlier than the edge being scored.

One seed on the generated corpus, 1,666 transactions and 112 illicit edges:

| Model | Test PR-AUC | Test minority F1 |
| --- | ---: | ---: |
| Rules | 0.173 | 0.286 |
| LightGBM | 0.186 | 0.000 |
| Temporal GINe | 0.837 | 0.800 |
| Stack | 0.888 | 0.727 |

LightGBM's minority F1 is 0 at the validation threshold because its highest test scores are benign bursts. Precision at 25 is 0. The graph network's test ring recovery at account-set Jaccard 0.5 is 1.0 on 4 held-out patterns, with precision 0.667. Removing reverse message passing drops its PR-AUC from 0.837 to 0.567. The full table, precision at 25 / 50 / 100, and the ablations are in [docs/evaluation-report.md](docs/evaluation-report.md).

These numbers are not a score on IBM AMLworld and they are not a bank result. The published reference for a later reproduction is Egressy et al., AAAI 2024, [arXiv:2306.11586](https://arxiv.org/abs/2306.11586): on AML Small HI, GIN minority-class F1 rises from 28.7% to 57.2% after reverse message passing, port numbering, and ego ids, under a plain timestamp split. That protocol is recorded in [docs/reference-baseline.md](docs/reference-baseline.md). It has not been rerun here.

## Investigator API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Process up, which models are loaded, which source is active |
| `POST` | `/v1/sources/ibm` | Replace the window with labeled IBM rings |
| `POST` | `/v1/demo` | Replace the window with the scripted day |
| `POST` | `/v1/transactions:batch` | Append transfers and rescore |
| `GET` | `/v1/rings` | Ranked queue |
| `GET` | `/v1/rings/{id}` | Ring, members, and edges |
| `POST` | `/v1/rings/{id}/disposition` | `confirm`, `dismiss`, or `escalate` |
| `GET` | `/v1/rings/{id}/audit` | Append-only case events |
| `GET` | `/v1/accounts/{id}/neighborhood` | Two-hop neighborhood |
| `GET` | `/v1/metrics/drift` | Early versus late score means |

## Development

```bash
make check    # ruff and pytest
make train    # writes artifacts/run, which is gitignored
make data     # small development world and docs/week1-split-stats.md
```

`make up` starts the optional compose services. Tests and the desk do not need them.

Decisions that should stay stable are in `docs/adr/`. The model card is `docs/model-card.md`. The product requirements are `docs/PRD.md`.

## License and citation

The code is [Apache-2.0](LICENSE). IBM transaction files, if you download them, remain under CDLA-Sharing-1.0 and must not be committed.

If you build on the data generator, cite Altman et al., 2023. If you build on the graph-network adaptations, cite Egressy et al., AAAI 2024.
