import type { Member } from "./types";

export function money(value: number): string {
  return new Intl.NumberFormat("en-US", {
    style: "currency",
    currency: "USD",
    maximumFractionDigits: 0,
  }).format(value);
}

export function ringValue(members: Member[]): number {
  return members.reduce((sum, member) => sum + member.inflow, 0);
}

export function spanHours(start: string, end: string): number {
  return Math.max(0, (Date.parse(end) - Date.parse(start)) / 3_600_000);
}

export function spanLabel(start: string, end: string): string {
  const hours = spanHours(start, end);
  if (hours < 1) return `${Math.round(hours * 60)}m`;
  if (hours < 48) return `${hours.toFixed(1)}h`;
  return `${(hours / 24).toFixed(1)}d`;
}

export function clock(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function accountName(node: string): string {
  const parts = node.split("|");
  return parts.length > 1 ? parts.slice(1).join("|") : node;
}

export function bankName(node: string): string {
  return node.includes("|") ? node.split("|")[0] : "";
}

export function roleMark(role: string): string {
  if (role === "source") return "S";
  if (role === "mule") return "M";
  if (role === "collector") return "C";
  if (role === "cash-out") return "O";
  return "·";
}

export function dwellLabel(previous: string, next: string): string {
  const minutes = Math.max(0, (Date.parse(next) - Date.parse(previous)) / 60_000);
  if (minutes < 90) return `${Math.round(minutes)}m dwell`;
  return `${(minutes / 60).toFixed(1)}h dwell`;
}
