// Settings, controls table and credits. Shared by the title and the pause screen.
import { h } from './dom.ts';
import { keyLabel, type Binding as SimBinding } from '../sim/controls.ts';
import type { Settings } from './model.ts';

interface Row { action: string; keys: string[]; pad: string; touch: string }

/** The sim's binding table, regrouped by what you are doing, plus the keys the interface owns. */
function groups(bs: readonly SimBinding[]): [string, Row[]][] {
  const row = (b: SimBinding, action: string): Row => ({ action, keys: b.keys.filter((k) => k !== 'ShiftRight').map(keyLabel), pad: b.gamepad, touch: b.touch });
  const flight = bs.filter((b) => b.freefall !== b.canopy), app = bs.filter((b) => b.freefall === b.canopy);
  return [
    ['Freefall', flight.filter((b) => b.freefall).map((b) => row(b, b.freefall))],
    ['Canopy', flight.filter((b) => b.canopy).map((b) => row(b, b.canopy))],
    ['Any time', [{ action: 'Look around', keys: ['Mouse'], pad: 'Right stick', touch: 'Right thumb, in freefall' }, ...app.map((b) => row(b, b.freefall)),
      { action: 'Feet or metres', keys: ['Tab'], pad: '', touch: '' }, { action: 'Full screen', keys: ['F'], pad: '', touch: '' }]],
  ];
}

type Commit = (key: keyof Settings) => void;

export function settingsPanel(st: Settings, commit: Commit): { el: HTMLElement; sync(): void } {
  const syncs: (() => void)[] = [];
  const row = (label: string, ctl: HTMLElement) => h('div.set', null, h('span.lab', null, label), ctl);

  const choice = <K extends keyof Settings>(label: string, key: K, opts: [Settings[K], string][]) => {
    const btns = opts.map(([v, t]) => h('button.opt', { type: 'button', role: 'radio', onclick: () => { st[key] = v; sync(); commit(key); } }, t));
    const sync = () => btns.forEach((b, i) => { const on = st[key] === opts[i]![0]; b.setAttribute('aria-checked', String(on)); });
    syncs.push(sync); sync();
    return row(label, h('div.opts', { role: 'radiogroup', 'aria-label': label }, ...btns));
  };
  const slide = (label: string, key: 'renderScale' | 'master' | 'music' | 'effects' | 'voice' | 'cameraShake', min = 0) => {
    const out = h('output');
    const i = h('input', { type: 'range', min: min * 100, max: 100, step: 5, 'aria-label': label, 'data-axis': 'x' });
    const sync = () => { const v = Math.round(st[key] * 100); i.value = String(v); out.textContent = v + '%'; i.style.setProperty('--p', String((v - min * 100) / (100 - min * 100))); };
    i.addEventListener('input', () => { st[key] = Number(i.value) / 100; sync(); commit(key); });
    syncs.push(sync); sync();
    return row(label, h('div.slide', null, i, out));
  };
  const flag = (label: string, key: 'motionBlur' | 'invertLook' | 'subtitles' | 'assist') => choice(label, key, [[true, 'On'], [false, 'Off']]);

  const el = h('div.settings', null,
    h('section', null, h('h3', null, 'Picture'),
      choice('Quality', 'quality', [['auto', 'Auto'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']]),
      slide('Render scale', 'renderScale', 0.5), slide('Camera shake', 'cameraShake'), flag('Motion blur', 'motionBlur')),
    h('section', null, h('h3', null, 'Sound'),
      slide('Master', 'master'), slide('Music', 'music'), slide('Effects', 'effects'), slide('Voice', 'voice')),
    h('section', null, h('h3', null, 'Flight'),
      choice('Units', 'units', [['imperial', 'Feet, mph'], ['metric', 'Metres, km/h']]),
      choice('Instruments', 'hud', [['full', 'Full'], ['minimal', 'Altitude only'], ['off', 'Off']]),
      flag('Fly itself when I let go', 'assist'), flag('Subtitles', 'subtitles'), flag('Invert look', 'invertLook')));
  return { el, sync: () => syncs.forEach((f) => f()) };
}

/** On a touch device the table lists gestures; keys and gamepad otherwise. */
export function controlsTable(bs: readonly SimBinding[], touch: boolean): HTMLElement {
  if (touch) {
    const said = groups(bs).map(([name, list]) => [name, list.filter((b) => b.touch)] as const).filter(([, l]) => l.length);
    return h('div.controls', null, ...said.map(([name, list]) => h('section', null, h('h3', null, name), ...list.map((b) => h('div.ctl.t', null, h('span.lab', null, b.action), h('span', null, b.touch))))));
  }
  return h('div.controls', null, ...groups(bs).map(([name, list]) => h('section', null, h('h3', null, name),
    ...list.map((b) => h('div.ctl', null, h('span.lab', null, b.action), h('span.caps', null, ...b.keys.map((k) => h('kbd', null, k))), h('span.pad', null, b.pad))))));
}

// ---------------------------------------------------------------- credits
export interface CreditItem { what: string; author: string; licence: string; source?: string; url?: string; note?: string }
export interface CreditsFile {
  version: 1;
  /** one short line per site, always visible while that site is on screen */
  mapAttribution: Partial<Record<string, string>>;
  sections: { title: string; items: CreditItem[] }[];
}

export async function loadCredits(url: string): Promise<CreditsFile | null> {
  try {
    const r = await fetch(url);
    if (!r.ok) return null;
    const j = (await r.json()) as CreditsFile;
    return Array.isArray(j.sections) ? j : null;
  } catch { return null; }
}

export function creditsPanel(c: CreditsFile | null): HTMLElement {
  if (!c) return h('p.none', null, 'The credits file could not be loaded. Reload the page to try again.');
  const safe = (u?: string) => (u && /^https?:\/\//.test(u) ? u : null);
  return h('div.credits', null, ...c.sections.map((s) => h('section', null, h('h3', null, s.title),
    ...s.items.map((i) => {
      const u = safe(i.url);
      return h('div.cr', null, h('span.what', null, i.what), h('span.who', null, i.author, i.note ? h('em', null, i.note) : null),
        u ? h('a', { href: u, target: '_blank', rel: 'noreferrer noopener', 'aria-label': `${i.licence}, ${i.what}, opens in a new tab` }, i.licence) : h('span', null, i.licence));
    }))));
}
