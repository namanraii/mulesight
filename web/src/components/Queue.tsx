import { ringValue, spanLabel } from "../format";
import type { Ring } from "../types";

type Props = {
  rings: Ring[];
  selectedId: string | null;
  query: string;
  status: string;
  onQuery: (value: string) => void;
  onStatus: (value: string) => void;
  onOpen: (id: string) => void;
};

export function Queue({ rings, selectedId, query, status, onQuery, onStatus, onOpen }: Props) {
  return (
    <section className="queue">
      <div className="queue-tools">
        <input id="queue-search" value={query} placeholder="Search account or pattern" onChange={(event) => onQuery(event.target.value)} />
        <select value={status} aria-label="Status" onChange={(event) => onStatus(event.target.value)}>
          <option value="all">All statuses</option>
          <option value="open">Open</option>
          <option value="confirm">Confirmed</option>
          <option value="dismiss">Dismissed</option>
          <option value="escalate">Escalated</option>
        </select>
      </div>
      {rings.length === 0 ? <p className="queue-empty">Nothing in this filter.</p> : null}
      <ul>
        {rings.map((ring) => (
          <li key={ring.ring_id}>
            <button type="button" className={ring.ring_id === selectedId ? "card on" : "card"} onClick={() => onOpen(ring.ring_id)}>
              <span className="card-score">{ring.score.toFixed(2)}</span>
              <span className="card-main">
                <span className="card-title">
                  <strong>{(ring.typologies[0] ?? "unclassified").replaceAll("-", " ")}</strong>
                  <em className={ring.status}>{ring.status}</em>
                </span>
                <small>
                  {ringValue(ring.members) ? `$${Math.round(ringValue(ring.members)).toLocaleString()}` : "$0"} · {ring.members.length} accounts · {spanLabel(ring.first_ts, ring.last_ts)}
                </small>
              </span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
