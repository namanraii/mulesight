type Props = {
  onOpen: () => void;
  onDemo: () => void;
  onIbm: () => void;
  busy: boolean;
};

export function Landing({ onOpen, onDemo, onIbm, busy }: Props) {
  return (
    <main className="landing">
      <header className="land-top">
        <div className="brand">
          <span>MS</span>
          <strong>MuleSight</strong>
        </div>
        <button type="button" onClick={onOpen}>
          Open desk
        </button>
      </header>
      <section className="land-hero">
        <div>
          <p className="kicker">Synthetic investigation desk</p>
          <h1>See the ring, not the single transfer.</h1>
          <p className="lede">
            Ordinary payments hide a mule scheme. MuleSight keeps the transaction graph in time order,
            scores each hop, and hands the investigator a ring with the accounts, the path, and the evidence.
          </p>
          <div className="land-actions">
            <button type="button" className="demo" disabled={busy} onClick={onIbm}>
              {busy ? "Loading…" : "Open IBM HI-Small"}
            </button>
            <button type="button" disabled={busy} onClick={onDemo}>
              Watch the scripted day
            </button>
            <button type="button" onClick={onOpen}>
              Enter an empty desk
            </button>
          </div>
        </div>
        <figure className="land-figure" aria-hidden="true">
          <svg viewBox="0 0 420 320">
            <path d="M 90 70 Q 210 20 330 70" />
            <path d="M 330 70 Q 390 160 330 250" />
            <path d="M 330 250 Q 210 300 90 250" />
            <path d="M 90 250 Q 30 160 90 70" />
            <g className="n" transform="translate(90 70)"><circle r="26" /><text y="5">A</text></g>
            <g className="n" transform="translate(330 70)"><circle r="26" /><text y="5">B</text></g>
            <g className="n" transform="translate(330 250)"><circle r="26" /><text y="5">C</text></g>
            <g className="n" transform="translate(90 250)"><circle r="26" /><text y="5">D</text></g>
          </svg>
          <figcaption>One cycle. Four hops. One case.</figcaption>
        </figure>
      </section>
      <section className="land-points">
        <article>
          <h2>The ring is the case</h2>
          <p>Analysts review a connected scheme with roles, not a list of transactions that each look normal.</p>
        </article>
        <article>
          <h2>No future in the score</h2>
          <p>A transfer is scored from earlier events only. A ring is kept on one side of the time split.</p>
        </article>
        <article>
          <h2>A score waits for a person</h2>
          <p>Confirm, dismiss, or escalate. The note is stored. Nothing here is a finding about a real customer.</p>
        </article>
      </section>
    </main>
  );
}
