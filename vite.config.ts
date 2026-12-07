import { defineConfig } from 'vite';

// A relative base keeps every asset URL valid both on localhost and when the
// build is served from a GitHub Pages project sub-path (e.g. /atelier-3d/).
export default defineConfig({
  base: './',
});
