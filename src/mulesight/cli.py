"""Command line for data prep, training, and the investigator API."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from mulesight import __version__
from mulesight.core.ingest import ingest_files
from mulesight.core.splits import assign_splits, split_summary, write_splits
from mulesight.eval.report import render_split_report
from mulesight.sim.generate import simulate, write_simulation


def _cmd_simulate(args: argparse.Namespace) -> int:
    frame, patterns = simulate(n_background=args.n_background, seed=args.seed)
    out = Path(args.out)
    write_simulation(frame, patterns, out)
    print(f"Wrote {len(frame)} transactions and {len(patterns)} patterns to {out}")
    return 0


def _cmd_ingest(args: argparse.Namespace) -> int:
    patterns = Path(args.patterns) if args.patterns else None
    result = ingest_files(Path(args.csv), patterns, Path(args.out))
    print(
        f"Ingested {len(result.frame)} transactions, "
        f"{result.unmatched_members} unmatched pattern members, "
        f"hash {result.data_hash}"
    )
    return 0


def _cmd_split(args: argparse.Namespace) -> int:
    frame = pd.read_parquet(args.parquet)
    assigned, boundaries = assign_splits(frame, train_frac=args.train_frac, val_frac=args.val_frac)
    summary = write_splits(assigned, boundaries, Path(args.out))
    print(
        "Splits "
        f"train={summary['counts']['train']} "
        f"val={summary['counts']['val']} "
        f"test={summary['counts']['test']} "
        f"moved={summary['rows_moved_onto_pattern_split']}"
    )
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    frame = pd.read_parquet(args.splits)
    assigned, boundaries = assign_splits(frame)
    fresh = split_summary(assigned, boundaries)
    text = render_split_report(fresh)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"Wrote {out}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    from mulesight.models.train import render_model_card, run_training

    report = run_training(
        Path(args.out),
        seed=args.seed,
        n_background=args.n_background,
        rings_per_type=args.rings_per_type,
        epochs=args.epochs,
        ablations=not args.no_ablations,
    )
    models = report["models"]
    assert isinstance(models, dict)
    for name in ("rules", "lightgbm", "gnn", "stack"):
        block = models[name]
        assert isinstance(block, dict)
        print(f"{name:10} f1={block['minority_f1']:.3f} pr_auc={block['pr_auc']}")
    print(f"Wrote {args.out}")
    evaluation = Path(args.out) / "evaluation.md"
    card = render_model_card(report)
    docs = Path("docs")
    if evaluation.exists() and docs.is_dir():
        (docs / "evaluation-report.md").write_text(evaluation.read_text())
        (docs / "model-card.md").write_text(card)
        print("Wrote docs/evaluation-report.md and docs/model-card.md")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from mulesight.api.app import create_app

    artifacts = Path(args.artifacts) if args.artifacts else None
    app = create_app(Path(args.db), artifacts)
    uvicorn.run(app, host="127.0.0.1", port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mulesight", description="MuleSight data, training, and API")
    parser.add_argument("--version", action="version", version=f"mulesight {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    simulate_cmd = commands.add_parser("simulate", help="Write a dev IBM-format dataset")
    simulate_cmd.add_argument("--out", required=True)
    simulate_cmd.add_argument("--seed", type=int, default=0)
    simulate_cmd.add_argument("--n-background", type=int, default=800)
    simulate_cmd.set_defaults(func=_cmd_simulate)

    ingest_cmd = commands.add_parser("ingest", help="Normalize an IBM CSV to Parquet")
    ingest_cmd.add_argument("--csv", required=True)
    ingest_cmd.add_argument("--patterns")
    ingest_cmd.add_argument("--out", required=True)
    ingest_cmd.set_defaults(func=_cmd_ingest)

    split_cmd = commands.add_parser("split", help="Assign temporal pattern-safe splits")
    split_cmd.add_argument("--parquet", required=True)
    split_cmd.add_argument("--out", required=True)
    split_cmd.add_argument("--train-frac", type=float, default=0.6)
    split_cmd.add_argument("--val-frac", type=float, default=0.2)
    split_cmd.set_defaults(func=_cmd_split)

    stats_cmd = commands.add_parser("stats", help="Write the split report")
    stats_cmd.add_argument("--splits", required=True)
    stats_cmd.add_argument("--out", required=True)
    stats_cmd.set_defaults(func=_cmd_stats)

    train_cmd = commands.add_parser("train", help="Train rules, LightGBM, GNN, and the stack")
    train_cmd.add_argument("--out", default="artifacts/run")
    train_cmd.add_argument("--seed", type=int, default=0)
    train_cmd.add_argument("--n-background", type=int, default=1200)
    train_cmd.add_argument("--rings-per-type", type=int, default=3)
    train_cmd.add_argument("--epochs", type=int, default=4)
    train_cmd.add_argument("--no-ablations", action="store_true")
    train_cmd.set_defaults(func=_cmd_train)

    serve_cmd = commands.add_parser("serve", help="Run the investigator API")
    serve_cmd.add_argument("--db", default="artifacts/mulesight.db")
    serve_cmd.add_argument("--artifacts", default="artifacts/run")
    serve_cmd.add_argument("--port", type=int, default=8000)
    serve_cmd.set_defaults(func=_cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
