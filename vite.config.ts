import fs from 'node:fs';
import path from 'node:path';
import { defineConfig, type Plugin } from 'vite';

/** Inputs of the bake tools. The game never fetches them, so they stay out of the published folder. */
const BAKE_ONLY = /^(buildings|roads|areas)\.json\.gz$|^trees\.(bin|json)$|^(strata|monuments)\.json$/;
const trim = (): Plugin => ({
  name: 'drop-bake-inputs', apply: 'build',
  closeBundle() { const d = path.resolve('dist/data'); if (fs.existsSync(d)) for (const s of fs.readdirSync(d)) for (const f of fs.readdirSync(path.join(d, s))) if (BAKE_ONLY.test(f)) fs.rmSync(path.join(d, s, f)); fs.rmSync(path.resolve('dist/assets/audio/subtitles.json'), { force: true }); },
});

export default defineConfig({
  base: './',
  plugins: [trim()],
  build: { target: 'es2023', assetsInlineLimit: 0, chunkSizeWarningLimit: 4000, sourcemap: false },
  server: { watch: { ignored: ['**/.cache/**', '**/assets_src/**', '**/shots/**', '**/tools/**', '**/docs/**'] } },
});
