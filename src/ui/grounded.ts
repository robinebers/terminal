// The page for visitors whose browser or device cannot run the game: one honest sentence, the film of all five jumps, and a way to take the
// link to a computer. For many people who open the public address this is the whole experience, so it is a page, not an error.
import { BASE, h, s, Txt } from './dom.ts';

export type Grounded = 'webgpu' | 'memory' | 'reset';

const TEXT: Record<Grounded, { head: string; body: string }> = {
  webgpu: { head: 'This one needs a newer browser', body: 'TERMINAL is drawn live with WebGPU, which works in Chrome or Edge 121 and newer, in Safari 26 and newer, and in Firefox 141 and newer on a computer.' },
  memory: { head: 'Not enough graphics memory', body: 'The jump needs more than this device can spare. Close other tabs and apps and try once more, or open it on a computer.' },
  reset: { head: 'The graphics were restarted', body: 'Your system reset the graphics device, and the jump went with it. Reload the page to start again.' },
};

type Act = (label: string, fn: () => void, o?: { first?: boolean }) => HTMLElement;

export function groundedPage(why: Grounded | string | undefined, act: Act, link: (label: string, fn: () => void) => HTMLElement): HTMLElement {
  const kind: Grounded | null = why === undefined ? 'webgpu' : why in TEXT ? (why as Grounded) : null;
  const t = kind ? TEXT[kind] : { head: 'The jump had to stop', body: why! };

  const said = new Txt();
  const copy = async () => {
    const url = location.origin + location.pathname;
    let ok = false;
    try { await navigator.clipboard.writeText(url); ok = true; } catch {
      const f = h('textarea', { readonly: true, 'aria-hidden': 'true', style: 'position:fixed;opacity:0;font-size:16px' }); f.value = url;
      document.body.append(f); f.select(); try { ok = document.execCommand('copy'); } catch { ok = false; } f.remove();
    }
    said.set(ok ? 'Copied. Paste it into a message to yourself.' : url); // when copying is blocked, the address itself is the help
  };
  const reload = () => location.reload();
  const buttons = kind === 'webgpu' ? [act('Copy link for your computer', () => void copy(), { first: true }), link('Check again', reload)]
    : kind === 'reset' ? [act('Reload', reload, { first: true }), link('Copy link', () => void copy())]
      : [act('Try again', reload, { first: true }), act('Copy link for your computer', () => void copy())];

  const video = h('video', { src: BASE + 'film.mp4', poster: BASE + 'share.jpg', preload: 'metadata', playsinline: true, 'aria-label': 'Film of the five jumps' });
  const play = h('button.play', { type: 'button', onclick: () => { video.controls = true; play.hidden = true; video.focus(); void video.play().catch(() => { /* the native controls are there now */ }); } },
    s('svg', { viewBox: '0 0 24 24', 'aria-hidden': 'true' }, s('path', { d: 'M6 3.5v17l14-8.5z' })) as unknown as HTMLElement, h('span', null, 'Play the film'));
  const film = h('figure', null, video, play, h('figcaption', null, 'All five jumps, filmed in the game.'));
  const page = h('div.grounded', null, h('div.say', null, h('h1', null, t.head), h('p.lead', null, t.body), h('div.row', null, ...buttons), h('p.said', { role: 'status' }, said.node)), film);
  video.addEventListener('error', () => { film.remove(); page.classList.add('alone'); });
  return page;
}
