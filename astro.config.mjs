// @ts-check
import { defineConfig } from 'astro/config';

// `site` is the public origin used for canonical URLs, OpenGraph tags, JSON-LD and the sitemap.
// It is set to the GitHub Pages origin so the absolute `/...` links used across the site keep
// resolving. If you deploy to a custom domain (e.g. https://kernel-arena.dev) or to a GitHub
// project Pages path, update `site` here to that exact public origin, without a trailing slash,
// e.g. "https://olyno.github.io/kernel-arena".
// https://astro.build/config
export default defineConfig({
  site: "https://olyno.github.io",
});
