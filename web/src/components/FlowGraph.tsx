import { useEffect, useMemo, useRef, useState } from "react";
import { accountName, money, roleMark } from "../format";
import type { Edge, Member } from "../types";

const ROLE_COLOR: Record<string, string> = {
  source: "#b45309",
  mule: "#1d4ed8",
  collector: "#6d28d9",
  "cash-out": "#c2410c",
};

type Props = {
  edges: Edge[];
  members: Member[];
  visibleUntil: number;
  onAccount: (id: string) => void;
};

export function FlowGraph({ edges, members, visibleUntil, onAccount }: Props) {
  const frame = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState({ width: 900, height: 560 });

  useEffect(() => {
    const node = frame.current;
    if (!node) return;
    const watch = new ResizeObserver(() => {
      setBox({ width: Math.max(320, node.clientWidth), height: Math.max(280, node.clientHeight) });
    });
    watch.observe(node);
    return () => watch.disconnect();
  }, []);

  const layout = useMemo(() => layoutGraph(edges, members, box.width, box.height), [box.height, box.width, edges, members]);
  const shown = new Set(edges.slice(0, visibleUntil).map((edge) => edge.tx_id));

  return (
    <div className="flow-frame" ref={frame}>
      <svg className="flow" viewBox={`0 0 ${box.width} ${box.height}`} role="img" aria-label="Ring of accounts and transfers">
        <defs>
          <marker id="arrowhead" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 0.8 L 7 4 L 0 7.2 z" fill="#1c1915" />
          </marker>
        </defs>
        {layout.edges.map((edge) => {
          const active = shown.has(edge.tx_id);
          const ends = trimEnds(edge.x1, edge.y1, edge.x2, edge.y2, 28);
          const dx = ends.x2 - ends.x1;
          const dy = ends.y2 - ends.y1;
          const length = Math.hypot(dx, dy) || 1;
          const bend = 36 + edge.lane * 18;
          const midX = (ends.x1 + ends.x2) / 2 + (-dy / length) * bend;
          const midY = (ends.y1 + ends.y2) / 2 + (dx / length) * bend;
          return (
            <g key={edge.tx_id} className={active ? "hop on" : "hop"}>
              <path d={`M ${ends.x1} ${ends.y1} Q ${midX} ${midY} ${ends.x2} ${ends.y2}`} />
              <text x={midX} y={midY - 8}>
                {money(edge.amount)}
              </text>
            </g>
          );
        })}
        {layout.nodes.map((node) => {
          const born = edges.slice(0, visibleUntil).some((edge) => edge.from === node.id || edge.to === node.id);
          return (
            <g
              key={node.id}
              className={born ? "acct" : "acct later"}
              transform={`translate(${node.x} ${node.y})`}
              onClick={() => onAccount(node.id)}
            >
              <circle r="22" fill="#fff" stroke={ROLE_COLOR[node.role] ?? "#1a1c19"} strokeWidth="2.5" />
              <text className="badge" textAnchor="middle" y="5" fill={ROLE_COLOR[node.role] ?? "#1a1c19"}>
                {roleMark(node.role)}
              </text>
              <text className="acct-name" textAnchor="middle" y="42">
                {accountName(node.id)}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function trimEnds(x1: number, y1: number, x2: number, y2: number, gap: number) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const length = Math.hypot(dx, dy) || 1;
  return {
    x1: x1 + (dx / length) * gap,
    y1: y1 + (dy / length) * gap,
    x2: x2 - (dx / length) * (gap + 6),
    y2: y2 - (dy / length) * (gap + 6),
  };
}

function layoutGraph(edges: Edge[], members: Member[], width: number, height: number) {
  const roles = new Map(members.map((member) => [member.node, member.role]));
  const ordered = [...edges].sort((a, b) => Date.parse(a.ts) - Date.parse(b.ts) || a.tx_id.localeCompare(b.tx_id));
  const ids: string[] = [];
  for (const edge of ordered) {
    if (!ids.includes(edge.from)) ids.push(edge.from);
    if (!ids.includes(edge.to)) ids.push(edge.to);
  }
  for (const member of members) {
    if (!ids.includes(member.node)) ids.push(member.node);
  }
  const rx = Math.max(80, width * 0.3);
  const ry = Math.max(70, height * 0.28);
  const positions = new Map(
    ids.map((id, index) => {
      const angle = -Math.PI / 2 + (index / Math.max(ids.length, 1)) * Math.PI * 2;
      return [id, { x: width / 2 + Math.cos(angle) * rx, y: height / 2 + Math.sin(angle) * ry }] as const;
    }),
  );
  const lanes = new Map<string, number>();
  const laidEdges = ordered.map((edge) => {
    const key = [edge.from, edge.to].sort().join("~");
    const lane = lanes.get(key) ?? 0;
    lanes.set(key, lane + 1);
    const from = positions.get(edge.from) ?? { x: width / 2, y: height / 2 };
    const to = positions.get(edge.to) ?? { x: width / 2 + 40, y: height / 2 };
    return { tx_id: edge.tx_id, amount: edge.amount_usd, x1: from.x, y1: from.y, x2: to.x, y2: to.y, lane };
  });
  const nodes = ids.map((id) => {
    const point = positions.get(id) ?? { x: width / 2, y: height / 2 };
    return { id, role: roles.get(id) ?? "mule", x: point.x, y: point.y };
  });
  return { nodes, edges: laidEdges };
}
