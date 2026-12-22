import type { APIContext } from "astro";
import challenges from "../data/challenges.json";
import submissions from "../data/submissions.json";
import { buildRouteGroups, normalizeUser } from "../lib/arena";

export function GET(context: APIContext) {
  const site = context.site ?? new URL("https://olyno.github.io");
  const { groups } = buildRouteGroups(challenges);
  const contributors = Array.from(
    new Set(submissions.map((s) => normalizeUser(s.owner || s.contributor)))
  ).filter(Boolean);

  const urls = [
    "/",
    "/pareto/",
    ...groups.map((g) => `/algo/${g.route}/`),
    ...contributors.map((user) => `/contributor/${user}/`),
  ];

  const items = urls
    .map((path) => `  <url><loc>${new URL(path, site).href}</loc></url>`)
    .join("\n");

  const xml = `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${items}\n</urlset>\n`;

  return new Response(xml, { headers: { "Content-Type": "application/xml" } });
}
