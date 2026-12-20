// Shared client-side SVG chart helpers and the block/bar timeline renderer used by all
// "over time" charts (overview progress, algo improvement, contributor contributions).

export function svgEl(tag: string, attrs: Record<string, string | number>, text?: string): SVGElement {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  if (text !== undefined) el.textContent = text;
  return el;
}

export function escapeHtml(text: string): string {
  return String(text)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

export function positionTip(tip: HTMLElement, xPct: number, yPct: number, accent: string): void {
  tip.style.setProperty("--tip-accent", accent);
  tip.hidden = false;
  if (xPct > 58) {
    tip.style.left = "auto";
    tip.style.right = `${Math.max(2, 100 - xPct + 2)}%`;
  } else {
    tip.style.right = "auto";
    tip.style.left = `${Math.max(2, xPct + 2)}%`;
  }
  if (yPct < 36) {
    tip.style.top = `${Math.min(72, yPct + 5)}%`;
  } else {
    tip.style.top = `${Math.max(4, yPct - 32)}%`;
  }
}

export interface TimelineBar {
  /** Bar height value in the caller's data units (height = floor - yAt(value)). */
  value: number;
  /** Bar fill color, color-coded by backend by the callers. */
  color: string;
  /** Tooltip HTML shown on hover/focus. */
  tipHtml: () => string;
  /** Tooltip accent color (backend color). */
  accent: string;
  /** Optional click handler (navigate to algo/contributor). */
  onClick?: () => void;
}

export interface TimelineTick {
  v: number;
  label: string;
  strong?: boolean;
}

export interface TimelineDateLabel {
  x: number;
  text: string;
  anchor: "start" | "middle" | "end";
}

export interface BarTimelineOptions {
  W: number;
  H: number;
  padL: number;
  padR: number;
  padT: number;
  padB: number;
  /** Baseline (bottom of bars) in pixel space, usually padT + PH. */
  floorY: number;
  /** Caller-provided value -> pixel y scale (log or linear). */
  yAt: (v: number) => number;
  ticks: TimelineTick[];
  bars: TimelineBar[];
  dateLabels: TimelineDateLabel[];
  tip: HTMLElement | null;
  emptyText: string;
  yTitle?: string;
  xTitle?: string;
}

export function renderBarTimeline(svg: SVGSVGElement, opts: BarTimelineOptions): void {
  const { W, H, padL, padR, padT, padB } = opts;
  const PW = W - padL - padR;
  const PH = H - padT - padB;
  svg.innerHTML = "";
  if (opts.tip) opts.tip.hidden = true;

  if (opts.bars.length === 0) {
    svg.appendChild(
      svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#52525B", "font-size": 14 }, opts.emptyText)
    );
    return;
  }

  opts.ticks.forEach((tick) => {
    const y = opts.yAt(tick.v);
    svg.appendChild(
      svgEl("line", {
        x1: padL,
        y1: y.toFixed(1),
        x2: W - padR,
        y2: y.toFixed(1),
        stroke: tick.strong ? "#111111" : "#E4E4E7",
        "stroke-width": tick.strong ? 1.5 : 1,
        "stroke-dasharray": tick.strong ? "" : "4 4",
      })
    );
    svg.appendChild(
      svgEl("text", {
        x: padL - 10,
        y: (y + 4).toFixed(1),
        "text-anchor": "end",
        fill: "#52525B",
        "font-family": "monospace",
        "font-size": 11,
        "font-weight": tick.strong ? 700 : 500,
      }, tick.label)
    );
  });

  const slotW = PW / opts.bars.length;
  const barW = Math.max(4, Math.min(26, slotW * 0.68));

  opts.bars.forEach((bar, idx) => {
    const cx = padL + slotW * (idx + 0.5);
    const topY = opts.yAt(bar.value);
    const bh = Math.max(3, opts.floorY - topY);
    const rect = svgEl("rect", {
      x: (cx - barW / 2).toFixed(1),
      y: topY.toFixed(1),
      width: barW.toFixed(1),
      height: bh.toFixed(1),
      rx: 3,
      fill: bar.color,
      "fill-opacity": 0.92,
      class: "scatter-node",
      tabindex: 0,
    });
    const showTip = () => {
      if (!opts.tip) return;
      opts.tip.innerHTML = bar.tipHtml();
      positionTip(opts.tip, (cx / W) * 100, (topY / H) * 100, bar.accent);
    };
    rect.addEventListener("mouseenter", showTip);
    rect.addEventListener("focus", showTip);
    rect.addEventListener("mouseleave", () => {
      if (opts.tip) opts.tip.hidden = true;
    });
    if (bar.onClick) {
      rect.addEventListener("click", bar.onClick);
      rect.style.cursor = "pointer";
    }
    svg.appendChild(rect);
  });

  opts.dateLabels.forEach((lbl) => {
    svg.appendChild(
      svgEl("text", {
        x: lbl.x.toFixed(1),
        y: H - 12,
        "text-anchor": lbl.anchor,
        fill: "#52525B",
        "font-family": "monospace",
        "font-size": 11,
      }, lbl.text)
    );
  });

  if (opts.xTitle) {
    svg.appendChild(
      svgEl("text", {
        x: padL + PW / 2,
        y: H - 1,
        "text-anchor": "middle",
        fill: "#18181B",
        "font-size": 11,
        "font-weight": 700,
      }, opts.xTitle)
    );
  }
  if (opts.yTitle) {
    svg.appendChild(
      svgEl("text", {
        x: 16,
        y: padT + PH / 2,
        "text-anchor": "middle",
        fill: "#18181B",
        "font-size": 11,
        "font-weight": 700,
        transform: `rotate(-90 16 ${padT + PH / 2})`,
      }, opts.yTitle)
    );
  }
}

/** Sample up to `maxCount` chronological date labels across pts.length slots. */
export function sampleDateLabels(
  count: number,
  maxCount: number,
  xAt: (i: number) => number,
  dateAt: (i: number) => string
): TimelineDateLabel[] {
  const labelCount = Math.min(maxCount, count);
  const labels: TimelineDateLabel[] = [];
  for (let k = 0; k < labelCount; k++) {
    const idx = labelCount === 1 ? 0 : Math.round((k / (labelCount - 1)) * (count - 1));
    const anchor = labelCount === 1 || count === 1 ? "middle" : k === 0 ? "start" : k === labelCount - 1 ? "end" : "middle";
    labels.push({ x: xAt(idx), text: dateAt(idx), anchor });
  }
  return labels;
}
