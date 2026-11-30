// Browser-side hydration helper for interactive explorers.
// Bundled once with esbuild code splitting so React and ReactDOM are shared across all explorers.
import { createElement } from 'react';
import { hydrateRoot } from 'react-dom/client';

export function hydrate(target, Component, props = {}) {
  const el = typeof target === 'string' ? document.querySelector(target) : target;
  if (!el) return;
  const options = el.id ? { identifierPrefix: `${el.id}-` } : undefined;
  hydrateRoot(el, createElement(Component, props), options);
}
