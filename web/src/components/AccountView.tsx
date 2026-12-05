import { useEffect, useMemo, useState } from "react";
import { loadNeighborhood } from "../api";
import { accountName, bankName, clock, money } from "../format";
import type { Neighborhood } from "../types";

type Props = {
  id: string;
  onBack: () => void;
  onOpen: (id: string) => void;
};

export function AccountView({ id, onBack, onOpen }: Props) {
  const [data, setData] = useState<Neighborhood | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    setData(null);
    loadNeighborhood(id)
      .then(setData)
      .catch((reason: unknown) => setError(String(reason)));
  }, [id]);

  const totals = useMemo(() => {
    if (!data) return { in: 0, out: 0 };
    return {
      out: data.edges.filter((edge) => edge.from === id).reduce((sum, edge) => sum + edge.amount_usd, 0),
      in: data.edges.filter((edge) => edge.to === id).reduce((sum, edge) => sum + edge.amount_usd, 0),
    };
  }, [data, id]);

  const timeline = useMemo(() => {
    if (!data) return [];
    return [...data.edges].sort((a, b) => Date.parse(a.ts) - Date.parse(b.ts));
  }, [data]);

  return (
    <section className="account">
      <button type="button" onClick={onBack}>
        Back
      </button>
      <header className="page-head">
        <div>
          <p className="kicker">Account 360 · bank {bankName(id) || "—"}</p>
          <h2>{accountName(id)}</h2>
        </div>
        {data ? (
          <dl className="stats">
            <div>
              <dt>In</dt>
              <dd>{money(totals.in)}</dd>
            </div>
            <div>
              <dt>Out</dt>
              <dd>{money(totals.out)}</dd>
            </div>
            <div>
              <dt>Neighbors</dt>
              <dd>{Math.max(0, data.nodes.length - 1)}</dd>
            </div>
          </dl>
        ) : null}
      </header>
      {error ? <p className="banner">{error}</p> : null}
      {!data && !error ? <p className="loading">Loading the 2-hop window…</p> : null}
      {data ? (
        <div className="account-grid">
          <div>
            <h3>Counterparties</h3>
            <ul className="neighbors">
              {data.nodes
                .filter((node) => node !== id)
                .map((node) => (
                  <li key={node}>
                    <button type="button" onClick={() => onOpen(node)}>
                      {accountName(node)}
                      <small>bank {bankName(node)}</small>
                    </button>
                  </li>
                ))}
            </ul>
          </div>
          <div>
            <h3>Behavior</h3>
            <ol className="timeline">
              {timeline.map((edge) => {
                const outgoing = edge.from === id;
                const other = outgoing ? edge.to : edge.from;
                return (
                  <li key={edge.tx_id}>
                    <span className={outgoing ? "dir out" : "dir in"}>{outgoing ? "Out" : "In"}</span>{" "}
                    <button type="button" className="link" onClick={() => onOpen(other)}>
                      {accountName(other)}
                    </button>
                    <small>
                      {money(edge.amount_usd)} · {clock(edge.ts)} · score {edge.score.toFixed(2)}
                    </small>
                  </li>
                );
              })}
            </ol>
          </div>
        </div>
      ) : null}
    </section>
  );
}
