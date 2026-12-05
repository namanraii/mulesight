export type Member = {
  node: string;
  role: string;
  inflow: number;
  outflow: number;
};

export type Edge = {
  tx_id: string;
  from: string;
  to: string;
  ts: string;
  amount_usd: number;
  score: number;
};

export type Ring = {
  ring_id: string;
  score: number;
  status: string;
  first_ts: string;
  last_ts: string;
  typologies: string[];
  narrative: string;
  members: Member[];
  edge_ids: string[];
  evidence_edge_ids: string[];
  edges?: Edge[];
};

export type Neighborhood = {
  node: string;
  nodes: string[];
  edges: Edge[];
};

export type ModelStatus = {
  rules: boolean;
  lightgbm: boolean;
  gnn: boolean;
  stack: boolean;
  threshold: number;
  active: string;
  source?: string;
};

export type AuditEvent = {
  action: string;
  notes: string;
  created_at: string;
};

export type Drift = {
  n: number;
  early_mean: number | null;
  late_mean: number | null;
  shift: number | null;
};

export type Route =
  | { page: "queue" }
  | { page: "case"; id: string }
  | { page: "account"; id: string; fromCase?: string }
  | { page: "monitor" };
