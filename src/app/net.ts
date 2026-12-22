// Every file of the game comes through here: whole bodies only, more tries when the line drops, and a byte count for the loading screen.
export const net = { /** bytes received since the page opened */ loaded: 0, /** requests that are being repeated right now */ retrying: 0, /** time of the last byte, ms */ last: 0 };

const TRIES = 5;
export function installNet() {
  const plain = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input), document.baseURI); const method = init?.method ?? (input instanceof Request ? input.method : 'GET');
    if (url.origin !== location.origin || method !== 'GET') return plain(input, init);
    let waiting = false;
    try {
      for (let k = 1; ; k++) {
        try {
          const r = await plain(input, k > 1 ? { ...init, cache: 'reload' } : init); if (!r.ok || !r.body) { if (r.status < 500 && r.status !== 429) return r; throw new Error(`HTTP ${r.status}`); }
          const parts: Uint8Array<ArrayBuffer>[] = []; const reader = r.body.getReader(); for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value as Uint8Array<ArrayBuffer>); net.loaded += value.length; net.last = performance.now(); }
          if (waiting) { waiting = false; net.retrying--; } const headers = new Headers(r.headers); headers.delete('content-encoding'); headers.delete('content-length');
          // models are published gzipped under their own name (tools/publish.py); whoever asked for one gets the plain file
          const body = new Blob(parts); const zipped = parts[0]?.[0] === 0x1f && parts[0][1] === 0x8b && !url.pathname.endsWith('.gz'); return new Response(zipped ? body.stream().pipeThrough(new DecompressionStream('gzip')) : body, { status: 200, headers });
        } catch (x) { if (k >= TRIES || init?.signal?.aborted) throw x; if (!waiting) { waiting = true; net.retrying++; } await new Promise((s) => setTimeout(s, 350 * 2 ** k)); }
      }
    } finally { if (waiting) net.retrying--; }
  };
}
