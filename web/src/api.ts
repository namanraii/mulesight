import type { AuditEvent, Drift, ModelStatus, Neighborhood, Ring } from "./types";

export async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) {
    throw new Error(`${response.status} ${path}`);
  }
  return response.json() as Promise<T>;
}

export async function postJson<T>(path: string, body?: unknown): Promise<T> {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!response.ok) {
    throw new Error(`${response.status} ${path}`);
  }
  return response.json() as Promise<T>;
}

export function loadRings(): Promise<{ rings: Ring[] }> {
  return getJson("/v1/rings");
}

export function loadRing(id: string): Promise<Ring> {
  return getJson(`/v1/rings/${encodeURIComponent(id)}`);
}

export function loadAudit(id: string): Promise<{ events: AuditEvent[] }> {
  return getJson(`/v1/rings/${encodeURIComponent(id)}/audit`);
}

export function loadNeighborhood(id: string): Promise<Neighborhood> {
  return getJson(`/v1/accounts/${encodeURIComponent(id)}/neighborhood?hops=2`);
}

export function loadModels(): Promise<ModelStatus> {
  return getJson("/v1/models");
}

export function loadDrift(): Promise<Drift> {
  return getJson("/v1/metrics/drift");
}

export function loadDemo(): Promise<{ accepted: number; rings: Ring[] }> {
  return postJson("/v1/demo");
}

export function loadIbm(): Promise<{ accepted: number; rings: Ring[]; source: string }> {
  return postJson("/v1/sources/ibm");
}

export function dispose(id: string, action: string, notes: string): Promise<Ring> {
  return postJson(`/v1/rings/${encodeURIComponent(id)}/disposition`, { action, notes });
}
