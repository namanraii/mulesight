import { useEffect, useMemo, useState } from "react";
import { dispose, loadAudit, loadRing } from "../api";
import { accountName, clock, money, ringValue, spanLabel } from "../format";
import type { AuditEvent, Ring } from "../types";
import { FlowGraph } from "./FlowGraph";

type Props = {
  id: string;
  onAccount: (id: string) => void;
};

export function Stage({ id, onAccount }: Props) {
  const [ring, setRing] = useState<Ring | null>(null);
  const [audit, setAudit] = useState<AuditEvent[]>([]);
  const [step, setStep] = useState(1);
  const [playing, setPlaying] = useState(false);
  const [notes, setNotes] = useState("");
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    let cancel = false;
    setRing(null);
    setPlaying(false);
    setMessage("");
    Promise.all([loadRing(id), loadAudit(id)])
      .then(([next, history]) => {
        if (cancel) return;
        setRing(next);
        setAudit(history.events);
        setStep(Math.max(1, next.edges?.length ?? 1));
      })
      .catch((reason: unknown) => setError(String(reason)));
    return () => {
      cancel = true;
    };
  }, [id]);

  const edges = useMemo(() => {
    const list = ring?.edges ?? [];
    return [...list].sort((a, b) => Date.parse(a.ts) - Date.parse(b.ts) || a.tx_id.localeCompare(b.tx_id));
  }, [ring]);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      setStep((current) => {
        if (current >= edges.length) {
          setPlaying(false);
          return current;
        }
        return current + 1;
      });
    }, 700);
    return () => window.clearInterval(timer);
  }, [edges.length, playing]);

  async function act(action: string) {
    try {
      const next = await dispose(id, action, notes);
      setRing({ ...next, edges: ring?.edges });
      setAudit((await loadAudit(id)).events);
      setMessage(action);
      setError("");
    } catch (reason) {
      setError(String(reason));
    }
  }

  if (error && !ring) return <p className="banner">{error}</p>;
  if (!ring) return <p className="stage-wait">Opening the ring…</p>;

  return (
    <section className="stage">
      <div className="stage-head">
        <div>
          <p className="kicker">{ring.ring_id}</p>
          <h2>
            {money(ringValue(ring.members))}
            <span> across {ring.members.length} accounts in {spanLabel(ring.first_ts, ring.last_ts)}</span>
          </h2>
        </div>
        <div className="score-pair">
          <span className={`chip ${ring.status}`}>{ring.status}</span>
          <strong>{ring.score.toFixed(2)}</strong>
        </div>
      </div>
      <FlowGraph edges={edges} members={ring.members} visibleUntil={step} onAccount={onAccount} />
      <div className="track">
        <button type="button" onClick={() => { setPlaying(false); setStep(1); }}>
          Start
        </button>
        <button type="button" aria-pressed={playing} onClick={() => setPlaying((value) => !value)}>
          {playing ? "Pause" : "Play"}
        </button>
        <ol>
          {edges.map((edge, index) => (
            <li key={edge.tx_id}>
              <button type="button" className={index < step ? "on" : ""} onClick={() => { setPlaying(false); setStep(index + 1); }}>
                <b>{index + 1}</b>
                {accountName(edge.from)} → {accountName(edge.to)}
                <small>{money(edge.amount_usd)}</small>
              </button>
            </li>
          ))}
        </ol>
      </div>
      <footer className="decision">
        <div className="who">
          <div className="tags">
            {(ring.typologies.length ? ring.typologies : ["unclassified"]).map((name) => (
              <span key={name} className="tag">{name}</span>
            ))}
          </div>
          <div className="pills">
            {ring.members.map((member) => (
              <button key={member.node} type="button" onClick={() => onAccount(member.node)}>
                {accountName(member.node)}
              </button>
            ))}
          </div>
        </div>
        <label>
          Notes
          <input value={notes} onChange={(event) => setNotes(event.target.value)} placeholder="Why this call" />
        </label>
        <div className="actions">
          <button type="button" onClick={() => act("confirm")}>Confirm</button>
          <button type="button" onClick={() => act("dismiss")}>Dismiss</button>
          <button type="button" className="hot" onClick={() => act("escalate")}>Escalate</button>
        </div>
        <p className="audit-line">
          {message ? <b>Recorded {message}. </b> : null}
          {error ? <b className="bad">{error}. </b> : null}
          {audit.length ? `Last ${audit[audit.length - 1].action} · ${clock(audit[audit.length - 1].created_at)}` : "No disposition yet."}
          {audit.at(-1)?.notes ? ` — ${audit.at(-1)?.notes}` : ""}
        </p>
      </footer>
    </section>
  );
}
