// Shared arena metadata & formatting helpers (safe for both Astro frontmatter and client scripts).

export interface BackendMeta {
  label: string;
  color: string;
}

export const BACKEND_INFO: Record<string, BackendMeta> = {
  cuda_sm121: { label: "SM121 (GB10)", color: "#FF4D00" },
  cuda: { label: "CUDA", color: "#16A34A" },
  rocm: { label: "ROCm", color: "#6D28D9" },
  metal: { label: "Metal", color: "#0096C7" },
  sycl: { label: "SYCL", color: "#2563EB" },
  cpu: { label: "CPU", color: "#4B5563" },
};

export const CATEGORY_OPTIONS: Array<{ id: string; label: string }> = [
  { id: "All", label: "All Categories" },
  { id: "gemm", label: "GEMM" },
  { id: "moe", label: "MoE" },
  { id: "attention", label: "Attention" },
  { id: "recurrence", label: "Recurrence" },
  { id: "norms", label: "Norms" },
  { id: "sampling", label: "Sampling" },
  { id: "quantization", label: "Quantization" },
  { id: "spec", label: "Speculative" },
  { id: "vision_media", label: "Vision" },
];

export const normalizeUser = (raw: string): string => {
  const c = (raw || "Olyno").trim();
  if (c === "@engine-champion" || c === "@Olyno" || c === "Olyno") return "Olyno";
  return c.replace(/^@+/, "");
};

export const subOrderNum = (id: string): number => {
  const m = String(id || "").match(/(\d+)/);
  return m ? Number.parseInt(m[1], 10) : 0;
};

export function formatSpeed(val: number): string {
  if (val >= 100) return `${val.toFixed(0)}×`;
  if (val >= 10) return `${val.toFixed(1)}×`;
  return `${val.toFixed(2)}×`;
}

export function formatLat(us: number): string {
  if (us >= 10000) return `${(us / 1000).toFixed(1)} ms`;
  if (us >= 1000) return `${(us / 1000).toFixed(2)} ms`;
  return `${us.toFixed(2)} µs`;
}

export function parseGbps(raw: string): number {
  const m = String(raw || "").match(/([0-9]+(?:\.[0-9]+)?)/);
  return m ? Number.parseFloat(m[1]) : 0;
}

export interface RouteEntry {
  id: string;
  algo: string;
  route?: string;
}

export interface RouteGroup<T extends RouteEntry> {
  route: string;
  primary: T;
  variants: T[];
}

export function routeOf(ch: { algo: string; route?: string }): string {
  return (ch.route || "").trim() || ch.algo;
}

export function buildRouteGroups<T extends RouteEntry>(challenges: T[]): {
  groups: RouteGroup<T>[];
  routeByChallengeId: Record<string, string>;
  routeByAlgo: Record<string, string>;
} {
  const byRoute = new Map<string, T[]>();
  const routeByChallengeId: Record<string, string> = {};
  const routeByAlgo: Record<string, string> = {};
  for (const ch of challenges) {
    const r = routeOf(ch);
    routeByChallengeId[ch.id] = r;
    routeByAlgo[ch.algo] = r;
    const list = byRoute.get(r) ?? [];
    list.push(ch);
    byRoute.set(r, list);
  }
  const groups: RouteGroup<T>[] = [];
  for (const [route, list] of byRoute.entries()) {
    const primary = list.find((c) => c.algo === route) ?? list[0];
    const variants = [primary, ...list.filter((c) => c !== primary)];
    groups.push({ route, primary, variants });
  }
  return { groups, routeByChallengeId, routeByAlgo };
}
