import { useCallback, useEffect, useMemo, useState } from "react";
import { loadDemo, loadIbm, loadModels, loadRings } from "./api";
import { AccountView } from "./components/AccountView";
import { Landing } from "./components/Landing";
import { Monitor } from "./components/Monitor";
import { Queue } from "./components/Queue";
import { Stage } from "./components/Stage";
import type { ModelStatus, Ring } from "./types";

export function App() {
  const [rings, setRings] = useState<Ring[]>([]);
  const [models, setModels] = useState<ModelStatus | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [status, setStatus] = useState("all");
  const [account, setAccount] = useState<string | null>(null);
  const [monitor, setMonitor] = useState(false);
  const [screen, setScreen] = useState<"land" | "desk">(() =>
    window.sessionStorage.getItem("mulesight-screen") === "desk" ? "desk" : "land",
  );

  function enterDesk() {
    window.sessionStorage.setItem("mulesight-screen", "desk");
    setScreen("desk");
  }

  const refresh = useCallback(async () => {
    const [payload, modelStatus] = await Promise.all([loadRings(), loadModels()]);
    setRings(payload.rings);
    setModels(modelStatus);
    setError("");
    setSelectedId((current) => current ?? payload.rings[0]?.ring_id ?? null);
  }, []);

  useEffect(() => {
    refresh().catch((reason: unknown) => setError(String(reason)));
    const timer = window.setInterval(() => {
      refresh().catch(() => undefined);
    }, 5000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const visible = useMemo(() => {
    const text = query.trim().toLowerCase();
    return rings
      .filter((ring) => status === "all" || ring.status === status)
      .filter((ring) => {
        if (!text) return true;
        return [ring.ring_id, ...ring.typologies, ...ring.members.map((member) => member.node)].join(" ").toLowerCase().includes(text);
      })
      .sort((a, b) => b.score - a.score);
  }, [query, rings, status]);

  useEffect(() => {
    if (!visible.length) return;
    if (!selectedId || !visible.some((ring) => ring.ring_id === selectedId)) {
      setSelectedId(visible[0].ring_id);
    }
  }, [selectedId, visible]);

  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      const target = event.target as HTMLElement;
      const typing = target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT";
      if (event.key === "/" && !typing) {
        event.preventDefault();
        document.getElementById("queue-search")?.focus();
        return;
      }
      if (typing) return;
      if (event.key === "Escape") {
        setAccount(null);
        setMonitor(false);
      }
      if (event.key === "m") setMonitor((open) => !open);
      const index = visible.findIndex((ring) => ring.ring_id === selectedId);
      if (event.key === "j" && index >= 0) setSelectedId(visible[Math.min(visible.length - 1, index + 1)].ring_id);
      if (event.key === "k" && index > 0) setSelectedId(visible[index - 1].ring_id);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedId, visible]);

  async function demo() {
    setBusy(true);
    setError("");
    try {
      await loadDemo();
      setQuery("");
      setStatus("all");
      setSelectedId(null);
      enterDesk();
      await refresh();
    } catch (reason) {
      setError(String(reason));
    } finally {
      setBusy(false);
    }
  }

  async function ibm() {
    setBusy(true);
    setError("");
    try {
      await loadIbm();
      setQuery("");
      setStatus("all");
      setSelectedId(null);
      enterDesk();
      await refresh();
    } catch (reason) {
      setError(String(reason));
    } finally {
      setBusy(false);
    }
  }

  if (screen === "land") {
    return (
      <>
        {error ? <p className="banner">{error}</p> : null}
        <Landing onOpen={enterDesk} onDemo={() => void demo()} onIbm={() => void ibm()} busy={busy} />
      </>
    );
  }

  return (
    <div className="shell">
      <header className="top">
        <button type="button" className="brand-btn" onClick={() => setScreen("land")}>
          <span>MS</span>
          <strong>MuleSight</strong>
        </button>
        <p className="model-line">
          {models?.source ? `${models.source} · ` : ""}
          {models ? `${models.active} · cutoff ${models.threshold.toFixed(2)}` : "API offline"}
        </p>
        <button type="button" disabled={busy} onClick={() => void ibm()}>
          IBM HI-Small
        </button>
        <button type="button" className={monitor ? "on" : ""} onClick={() => setMonitor((open) => !open)}>
          Monitor
        </button>
        <button type="button" className="demo" disabled={busy} onClick={() => void demo()}>
          {busy ? "Loading…" : rings.length ? "Replay scripted day" : "Load scripted day"}
        </button>
      </header>
      {error ? <p className="banner">{error}. Start the API on port 8000.</p> : null}
      <div className="workspace">
        <Queue
          rings={visible}
          selectedId={selectedId}
          query={query}
          status={status}
          onQuery={setQuery}
          onStatus={setStatus}
          onOpen={setSelectedId}
        />
        {selectedId ? (
          <Stage key={selectedId} id={selectedId} onAccount={setAccount} />
        ) : (
          <section className="stage empty-stage">
            <div>
              <h2>No ring on the desk</h2>
              <p>Load the scripted day. You get a cycle, a payroll burst, and a planted fan-out.</p>
              <button type="button" className="demo" onClick={() => void demo()}>Load scripted day</button>
            </div>
          </section>
        )}
      </div>
      {account ? (
        <div className="drawer">
          <AccountView id={account} onBack={() => setAccount(null)} onOpen={setAccount} />
        </div>
      ) : null}
      {monitor ? (
        <div className="drawer">
          <button type="button" onClick={() => setMonitor(false)}>Close</button>
          <Monitor models={models} />
        </div>
      ) : null}
    </div>
  );
}
