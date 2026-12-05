import { useEffect, useState } from "react";
import { loadDrift } from "../api";
import type { Drift, ModelStatus } from "../types";

export function Monitor({ models }: { models: ModelStatus | null }) {
  const [drift, setDrift] = useState<Drift | null>(null);
  useEffect(() => {
    loadDrift()
      .then(setDrift)
      .catch(() => setDrift(null));
  }, []);
  const early = drift?.early_mean ?? 0;
  const late = drift?.late_mean ?? 0;
  const scale = Math.max(early, late, 0.01);
  return (
    <section className="monitor">
      <div className="page-head">
        <div>
          <p className="kicker">Model desk</p>
          <h2>What is scoring the queue</h2>
        </div>
      </div>
      <div className="model-grid">
        <ModelCard name="Rules" on={models?.rules ?? false} copy="Typology thresholds on as-of degree, amount similarity, cycles, and pass-through." />
        <ModelCard name="LightGBM" on={models?.lightgbm ?? false} copy="Gradient-boosted baseline on the same as-of features." />
        <ModelCard name="Temporal GNN" on={models?.gnn ?? false} copy="Two-layer edge model with reverse messages, ego marks, and port numbers." />
        <ModelCard name="Stack" on={models?.stack ?? false} copy="Validation logistic blend. This is the active scorer when the artifact is loaded." />
      </div>
      <div className="drift">
        <h3>Score drift</h3>
        <p>
          Active model {models?.active ?? "—"} · threshold {models ? models.threshold.toFixed(3) : "—"} · {drift?.n ?? 0} scored transfers
        </p>
        <div className="bars" aria-hidden="true">
          <span>
            <i style={{ width: `${(early / scale) * 100}%` }} />
            Early {drift?.early_mean === null || drift?.early_mean === undefined ? "—" : drift.early_mean.toFixed(2)}
          </span>
          <span>
            <i style={{ width: `${(late / scale) * 100}%` }} />
            Late {drift?.late_mean === null || drift?.late_mean === undefined ? "—" : drift.late_mean.toFixed(2)}
          </span>
        </div>
        <p className="muted">
          Shift {drift?.shift === null || drift?.shift === undefined ? "—" : drift.shift.toFixed(3)}. A rising late mean means newer transfers are scoring hotter than the start of the replay.
        </p>
      </div>
    </section>
  );
}

function ModelCard({ name, on, copy }: { name: string; on: boolean; copy: string }) {
  return (
    <article className={on ? "model on" : "model"}>
      <header>
        <h3>{name}</h3>
        <span className={`chip ${on ? "confirm" : "dismiss"}`}>{on ? "loaded" : "absent"}</span>
      </header>
      <p>{copy}</p>
    </article>
  );
}
