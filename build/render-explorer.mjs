// Server-render an interactive explorer module (a JSX file with a default-exported React
// component) to HTML for a no-JS fallback, and bundle all used explorers for the browser
// with esbuild code splitting so React / ReactDOM live in one shared chunk.
import { build } from 'esbuild';
import { createElement } from 'react';
import { renderToString } from 'react-dom/server';
import { readFile } from 'node:fs/promises';
import path from 'node:path';

const NODE_MODULES = path.resolve(import.meta.dirname, '..', 'node_modules');

// Rewrite bare React imports to the host process's exact file:// URLs during SSR so that
// hooks (useState, useId, ...) share the single React instance used by renderToString.
const REACT_EXTERNALS = new Set([
  'react',
  'react/jsx-runtime',
  'react/jsx-dev-runtime',
  'react-dom',
  'react-dom/client',
]);

function hostReactPlugin() {
  return {
    name: 'host-react-externals',
    setup(pluginBuild) {
      pluginBuild.onResolve({ filter: /^react(-dom)?(\/.*)?$/ }, (args) => {
        if (!REACT_EXTERNALS.has(args.path)) return null;
        return { path: import.meta.resolve(args.path), external: true };
      });
    },
  };
}

export async function renderExplorer(file, { idPrefix } = {}) {
  const result = await build({
    entryPoints: [file],
    bundle: true,
    write: false,
    format: 'esm',
    platform: 'browser',
    jsx: 'automatic',
    loader: { '.jsx': 'jsx', '.js': 'jsx' },
    define: { 'process.env.NODE_ENV': '"production"' },
    plugins: [hostReactPlugin()],
    nodePaths: [NODE_MODULES],
    logLevel: 'silent',
  });
  const code = result.outputFiles[0].text;
  const mod = await import('data:text/javascript;base64,' + Buffer.from(code).toString('base64'));
  const Component = mod.default;
  if (typeof Component !== 'function') throw new Error(`${file}: no default export function`);
  const props = await loadProps(file);
  const options = idPrefix ? { identifierPrefix: `${idPrefix}-` } : undefined;
  const html = renderToString(createElement(Component, props), options);
  return { html, props };
}

// Bundle all used explorers + the shared hydrate entry into <outDir> as split ESM chunks.
export async function bundleExplorers(explorerEntries, outDir) {
  if (!explorerEntries.size) return;
  const entryPoints = {
    hydrate: path.join(import.meta.dirname, 'explorer-hydrate.mjs'),
    ...Object.fromEntries(explorerEntries),
  };
  await build({
    entryPoints,
    bundle: true,
    splitting: true,
    format: 'esm',
    platform: 'browser',
    minify: true,
    jsx: 'automatic',
    loader: { '.jsx': 'jsx', '.js': 'jsx' },
    define: { 'process.env.NODE_ENV': '"production"' },
    outdir: outDir,
    nodePaths: [NODE_MODULES],
    logLevel: 'silent',
  });
}

// An explorer gets optional data from a sibling <name>.props.json, same convention as diagrams.
async function loadProps(file) {
  const p = file.replace(/\.jsx?$/, '.props.json');
  try {
    return JSON.parse(await readFile(p, 'utf8'));
  } catch (e) {
    if (e.code === 'ENOENT') return {};
    throw e;
  }
}
