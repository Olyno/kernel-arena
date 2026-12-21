// Shared client-side SVG chart helpers and line-chart timeline renderer used by all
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

export interface LinePoint {
  xIdx: number;
  value: number;
  tipHtml: () => string;
  onClick?: () => void;
}

export interface LineSeries {
  id: string;
  label: string;
  color: string;
  points: LinePoint[];
  dashed?: boolean;
}

export interface LineTimelineOptions {
  W: number;
  H: number;
  padL: number;
  padR: number;
  padT: number;
  padB: number;
  slotCount: number;
  floorY: number;
  yAt: (v: number) => number;
  ticks: TimelineTick[];
  series: LineSeries[];
  xLabels: TimelineDateLabel[];
  tip: HTMLElement | null;
  emptyText: string;
  directionHint?: string;
  singlePointNote?: string;
  yTitle?: string;
  xTitle?: string;
}

export function renderLineTimeline(svg: SVGSVGElement, opts: LineTimelineOptions): void {
  const { W, H, padL, padR, padT, padB, floorY } = opts;
  const PW = W - padL - padR;
  const PH = H - padT - padB;
  svg.innerHTML = "";
  if (opts.tip) opts.tip.hidden = true;

  const totalPoints = opts.series.reduce((acc, s) => acc + s.points.length, 0);
  if (totalPoints === 0) {
    svg.appendChild(
      svgEl("text", { x: W / 2, y: H / 2, "text-anchor": "middle", fill: "#52525B", "font-size": 14 }, opts.emptyText)
    );
    return;
  }

  // Horizontal gridlines and Y ticks
  opts.ticks.forEach((tick) => {
    const y = opts.yAt(tick.v);
    if (y < padT - 4 || y > floorY + 4) return;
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
      svgEl(
        "text",
        {
          x: padL - 10,
          y: (y + 4).toFixed(1),
          "text-anchor": "end",
          fill: tick.strong ? "#111111" : "#52525B",
          "font-family": "monospace",
          "font-size": 11,
          "font-weight": tick.strong ? 700 : 500,
        },
        tick.label
      )
    );
  });

  // Subtle baseline axis along bottom of plot
  svg.appendChild(
    svgEl("line", {
      x1: padL,
      y1: floorY.toFixed(1),
      x2: W - padR,
      y2: floorY.toFixed(1),
      stroke: "#D4D4D8",
      "stroke-width": 1.2,
    })
  );

  // Direction hint pill in top-right corner
  if (opts.directionHint) {
    const pillW = Math.max(120, opts.directionHint.length * 6.4 + 18);
    svg.appendChild(
      svgEl("rect", {
        x: (W - padR - pillW).toFixed(1),
        y: (padT - 2).toFixed(1),
        width: pillW.toFixed(1),
        height: 19,
        rx: 4,
        fill: "#F8F9FB",
        stroke: "#E4E4E7",
        "stroke-width": 1,
      })
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: (W - padR - pillW / 2).toFixed(1),
          y: (padT + 11).toFixed(1),
          "text-anchor": "middle",
          fill: "#52525B",
          "font-family": "monospace",
          "font-size": 10,
          "font-weight": 700,
        },
        opts.directionHint
      )
    );
  }

  const xAt = (idx: number) => {
    if (opts.slotCount <= 1) return padL + PW / 2;
    const edgePad = Math.min(28, PW * 0.04);
    return padL + edgePad + (idx / (opts.slotCount - 1)) * (PW - edgePad * 2);
  };

  // Draw area + line per series first so markers sit on top
  opts.series.forEach((series) => {
    const pts = [...series.points].sort((a, b) => a.xIdx - b.xIdx);
    if (pts.length === 0) return;

    if (pts.length === 1) {
      const py = opts.yAt(pts[0].value);
      svg.appendChild(
        svgEl("line", {
          x1: padL,
          y1: py.toFixed(1),
          x2: W - padR,
          y2: py.toFixed(1),
          stroke: series.color,
          "stroke-width": 1.6,
          "stroke-dasharray": "6 5",
          "stroke-opacity": 0.6,
        })
      );
      if (opts.singlePointNote && opts.series.length === 1) {
        const noteY = py > padT + 36 ? py - 16 : py + 26;
        svg.appendChild(
          svgEl(
            "text",
            {
              x: (padL + PW / 2).toFixed(1),
              y: noteY.toFixed(1),
              "text-anchor": "middle",
              fill: "#71717A",
              "font-size": 11.5,
              "font-weight": 600,
            },
            opts.singlePointNote
          )
        );
      }
      return;
    }

    const coords = pts.map((p) => ({ x: xAt(p.xIdx), y: opts.yAt(p.value) }));
    const polyPts = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");

    if (opts.series.length <= 2) {
      const areaPath =
        `M ${coords[0].x.toFixed(1)},${floorY.toFixed(1)} ` +
        coords.map((c) => `L ${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ") +
        ` L ${coords[coords.length - 1].x.toFixed(1)},${floorY.toFixed(1)} Z`;
      svg.appendChild(
        svgEl("path", {
          d: areaPath,
          fill: series.color,
          "fill-opacity": opts.series.length === 1 ? 0.1 : 0.06,
          stroke: "none",
        })
      );
    }

    const lineAttrs: Record<string, string | number> = {
      fill: "none",
      stroke: series.color,
      "stroke-width": 2.6,
      "stroke-linejoin": "round",
      "stroke-linecap": "round",
      points: polyPts,
    };
    if (series.dashed) lineAttrs["stroke-dasharray"] = "6 4";
    svg.appendChild(svgEl("polyline", lineAttrs));
  });

  // Draw interactive points on top
  opts.series.forEach((series) => {
    series.points.forEach((pt) => {
      const cx = xAt(pt.xIdx);
      const cy = opts.yAt(pt.value);
      const g = svgEl("g", { class: "scatter-node", tabindex: 0 });
      g.appendChild(
        svgEl("circle", {
          cx: cx.toFixed(1),
          cy: cy.toFixed(1),
          r: series.points.length <= 24 ? 5.5 : 4.2,
          fill: series.color,
          stroke: "#FFFFFF",
          "stroke-width": 1.6,
        })
      );
      const showTip = () => {
        if (!opts.tip) return;
        opts.tip.innerHTML = pt.tipHtml();
        positionTip(opts.tip, (cx / W) * 100, (cy / H) * 100, series.color);
      };
      g.addEventListener("mouseenter", showTip);
      g.addEventListener("focus", showTip);
      g.addEventListener("mouseleave", () => {
        if (opts.tip) opts.tip.hidden = true;
      });
      if (pt.onClick) {
        g.addEventListener("click", pt.onClick);
        g.style.cursor = "pointer";
      }
      svg.appendChild(g);
    });
  });

  // X-axis date/step labels
  opts.xLabels.forEach((lbl) => {
    svg.appendChild(
      svgEl(
        "text",
        {
          x: lbl.x.toFixed(1),
          y: H - 14,
          "text-anchor": lbl.anchor,
          fill: "#52525B",
          "font-family": "monospace",
          "font-size": 11,
        },
        lbl.text
      )
    );
  });

  if (opts.xTitle) {
    svg.appendChild(
      svgEl("text", { x: padL + PW / 2, y: H - 2, "text-anchor": "middle", fill: "#18181B", "font-size": 11, "font-weight": 700 }, opts.xTitle)
    );
  }
  if (opts.yTitle) {
    svg.appendChild(
      svgEl(
        "text",
        {
          x: 16,
          y: padT + PH / 2,
          "text-anchor": "middle",
          fill: "#18181B",
          "font-size": 11,
          "font-weight": 700,
          transform: `rotate(-90 16 ${padT + PH / 2})`,
        },
        opts.yTitle
      )
    );
  }
}

/** Sample up to `maxCount` chronological date labels across `count` slots. */
export function sampleDateLabels(
  count: number,
  maxCount: number,
  xAt: (i: number) => number,
  dateAt: (i: number) => string
): TimelineDateLabel[] {
  if (count <= 0) return [];
  const labelCount = Math.min(maxCount, count);
  const labels: TimelineDateLabel[] = [];
  for (let k = 0; k < labelCount; k++) {
    const idx = labelCount === 1 ? 0 : Math.round((k / (labelCount - 1)) * (count - 1));
    const anchor = labelCount === 1 || count === 1 ? "middle" : k === 0 ? "start" : k === labelCount - 1 ? "end" : "middle";
    labels.push({ x: xAt(idx), text: dateAt(idx), anchor });
  }
  return labels;
}

export function lineXAt(idx: number, slotCount: number, padL: number, PW: number): number {
  if (slotCount <= 1) return padL + PW / 2;
  const edgePad = Math.min(28, PW * 0.04);
  return padL + edgePad + (idx / (slotCount - 1)) * (PW - edgePad * 2);
}
