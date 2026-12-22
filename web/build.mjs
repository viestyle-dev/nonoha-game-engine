// Build the one-file bundle for looking pages: node build.mjs (in the plugin's web/, after npm ci).
// Output: ../nonoha_game_engine/static/nge-view.bundle.js (ES module, minified, licences kept).
// three.js comes from the pinned npm package (the same 0.187.0 files as ../nonoha_game_engine/static/vendor/three-0.187.0).
// The nonoha client (an IIFE that sets `var NonohaClient`) is read where the plugin's tests read it
// (tests/js/nonoha-client-path.mjs): NONOHA_CLIENT_IIFE=<file>, or else the copy kept in
// web/vendor/nonoha-client-js-1.2.0/. It is wrapped as a module.
import * as esbuild from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const plugin = path.resolve(here, '..');
const { nonohaClientIife: clientFile } = await import(pathToFileURL(path.join(plugin, 'tests/js/nonoha-client-path.mjs')).href);
const outFile = path.join(plugin, 'nonoha_game_engine/static/nge-view.bundle.js');

const nonohaClient = {
  name: 'nonoha-client',
  setup(build) {
    build.onResolve({ filter: /^nonoha-client$/ }, () => ({ path: clientFile, namespace: 'nonoha-client' }));
    build.onLoad({ filter: /.*/, namespace: 'nonoha-client' }, () => ({
      contents: fs.readFileSync(clientFile, 'utf8') + '\nexport default NonohaClient;\n',
      loader: 'js',
      resolveDir: path.dirname(clientFile),
    }));
  },
};

const result = await esbuild.build({
  entryPoints: [path.join(here, 'nge-view-entry.js')],
  outfile: outFile,
  bundle: true,
  format: 'esm',
  platform: 'browser',
  target: ['es2020', 'safari15', 'chrome100'],
  minify: true,
  treeShaking: true,
  legalComments: 'eof',
  metafile: true,
  plugins: [nonohaClient],
  logLevel: 'warning',
});

const bytes = fs.readFileSync(outFile);
const gz = zlib.gzipSync(bytes, { level: 9 }).length;
fs.writeFileSync(path.join(here, 'meta.json'), JSON.stringify(result.metafile, null, 1));
const inputs = Object.entries(result.metafile.outputs[path.relative(process.cwd(), outFile)]?.inputs ?? {})
  .map(([k, v]) => [k.replace(/^.*node_modules\//, ''), v.bytesInOutput]).sort((a, b) => b[1] - a[1]).slice(0, 6);
console.log(`${path.relative(plugin, outFile)}: ${bytes.length} B, gzip ${gz} B`);
for (const [k, v] of inputs) console.log(`  ${v.toString().padStart(8)} B  ${k}`);
