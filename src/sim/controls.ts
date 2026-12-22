// Keyboard, mouse, gamepad and touch → Input. The only file in src/sim that touches the DOM.
//
//   const controls = createControls(canvas);
//   controls.onAction((a) => { if (a === 'camera') … });
//   each frame:  sim.step(dt, controls.update(dt, sim.state.phase));
//
// Freefall:  x = turn, y = pitch/drive, toggleR - toggleL = side-slide, boost = track, pull = throw the pilot chute.
// Canopy:    x = one toggle, toggleL/R = both toggles (flare), boost = front risers.
import { clamp, damp } from '../engine/math.ts';
import type { Input, Phase } from './types.ts';

/** Actions that steer the jumper, then actions that are only reported through onAction. */
export type FlightAction = 'forward' | 'back' | 'left' | 'right' | 'slideLeft' | 'slideRight' | 'boost' | 'pull';
export type AppAction = 'camera' | 'pause' | 'restart' | 'hud' | 'mute';
export type Action = FlightAction | AppAction;

export interface Binding {
  action: Action;
  /** KeyboardEvent.code values; replaced by rebind() */
  keys: string[];
  /** what it does in freefall and under canopy, for the help screen ('' = nothing) */
  freefall: string;
  canopy: string;
  mouse: string;
  gamepad: string;
  touch: string;
}

const row = (action: Action, keys: string[], freefall: string, canopy: string, mouse = '', gamepad = '', touch = ''): Binding => ({ action, keys, freefall, canopy, mouse, gamepad, touch });

/** The default bindings, in help-screen order. */
export const BINDINGS: readonly Binding[] = [
  row('forward', ['KeyW', 'ArrowUp'], 'Drive forward, hold to dive head-down', 'Front risers', '', 'Left stick', 'Left thumb'),
  row('back', ['KeyS', 'ArrowDown'], 'Slide back', 'Both toggles: brake and flare', 'Hold left button, pull down', 'Left stick', 'Right thumb, drag down'),
  row('left', ['KeyA', 'ArrowLeft'], 'Turn left', 'Left toggle', 'Hold left button, move left', 'Left stick', 'Left thumb'),
  row('right', ['KeyD', 'ArrowRight'], 'Turn right', 'Right toggle', 'Hold left button, move right', 'Left stick', 'Left thumb'),
  row('slideLeft', ['KeyQ'], 'Side-slide left', 'Left toggle', '', 'Left trigger', ''),
  row('slideRight', ['KeyE'], 'Side-slide right', 'Right toggle', '', 'Right trigger', ''),
  row('boost', ['ShiftLeft', 'ShiftRight'], 'Track', 'Front risers', '', 'Left bumper', 'Push the left thumb past the ring'),
  row('pull', ['Space'], 'Pull', 'Both toggles: flare', '', 'A', 'Swipe down on the right'),
  row('camera', ['KeyC'], 'Next camera', 'Next camera', '', 'Y', ''),
  row('pause', ['Escape', 'KeyP'], 'Pause', 'Pause', '', 'Menu', ''),
  row('restart', ['KeyR'], 'Jump again', 'Jump again', '', 'View', ''),
  row('hud', ['KeyH'], 'Show or hide the instruments', 'Show or hide the instruments', '', 'D-pad up', ''),
  row('mute', ['KeyM'], 'Sound on or off', 'Sound on or off', '', '', ''),
];

/** "KeyW" → "W", "ArrowUp" → "↑", for key caps in the UI. */
export function keyLabel(code: string): string {
  const named: Record<string, string> = { ArrowUp: '↑', ArrowDown: '↓', ArrowLeft: '←', ArrowRight: '→', ShiftLeft: 'Shift', ShiftRight: 'Right Shift', Escape: 'Esc', ControlLeft: 'Ctrl', ControlRight: 'Right Ctrl', AltLeft: 'Alt', AltRight: 'Right Alt' };
  return named[code] ?? code.replace(/^(Key|Digit)/, '').replace(/^Numpad/, 'Num ');
}

export interface ControlOptions {
  /** radians of free look per pixel of mouse travel */
  lookSpeed?: number;
  invertY?: boolean;
  /** seconds without mouse movement before the view drifts back to centre; 0 = never */
  recenterAfter?: number;
  /** lock the pointer on click (default true) */
  pointerLock?: boolean;
  /** replacement key lists, e.g. from settings */
  keys?: Partial<Record<Action, string[]>>;
}

export interface Controls {
  readonly input: Input;
  /** current bindings (own copy, reflects rebind) */
  readonly bindings: Binding[];
  /** what the player touched last, so the UI can show the right prompts */
  readonly device: 'keyboard' | 'gamepad' | 'touch';
  update(dt: number, phase: Phase): Input;
  onAction(fn: (a: AppAction) => void): () => void;
  /** Replaces the keys of an action and takes them away from any other. */
  rebind(action: Action, keys: string[]): void;
  resetBindings(): void;
  /** drop held keys and recentre, e.g. when a menu opens */
  clear(): void;
  dispose(): void;
}

const APP: readonly Action[] = ['camera', 'pause', 'restart', 'hud', 'mute'];
const LOOK_YAW = 2.6, LOOK_PITCH = 1.35;

/** Radial-free dead zone, then a soft centre: fine corrections stay fine, full deflection stays full. */
export function shapeAxis(v: number, dead = 0.12, expo = 1.6): number {
  const a = Math.abs(v);
  if (!(a > dead)) return 0;
  return Math.sign(v) * Math.pow(Math.min(1, (a - dead) / (0.97 - dead)), expo);
}

/** A key is on or off; a limb is not. Runs a value toward its target at a limited rate. */
const slew = (v: number, to: number, up: number, down: number, dt: number) => {
  const r = (Math.abs(to) > Math.abs(v) && to * v >= 0 ? up : down) * dt;
  return v + clamp(to - v, -r, r);
};
const soft = (v: number) => Math.sign(v) * Math.pow(Math.abs(v), 1.35);

export function createControls(el: HTMLElement, opts: ControlOptions = {}): Controls {
  const lookSpeed = opts.lookSpeed ?? 0.0022, recenter = opts.recenterAfter ?? 3, lock = opts.pointerLock ?? true;
  const input: Input = { x: 0, y: 0, toggleL: 0, toggleR: 0, boost: false, pull: false, lookYaw: 0, lookPitch: 0 };
  const defaults = () => BINDINGS.map((b) => ({ ...b, keys: [...(opts.keys?.[b.action] ?? b.keys)] }));
  let bindings = defaults();
  const map = new Map<string, Action>();
  const index = () => { map.clear(); for (const b of bindings) for (const k of b.keys) map.set(k, b.action); };
  index();

  const held = new Set<string>();
  const listeners = new Set<(a: AppAction) => void>();
  const buttons: boolean[] = [];
  let device: Controls['device'] = 'keyboard';
  let kx = 0, ky = 0, ks = 0, kb = 0; // slewed keyboard axes: turn, pitch, slide, both toggles
  let pullEdge = false, dragging = false, dragX = 0, dragY = 0;
  let yaw = 0, pitch = 0, still = 0;
  let stick: { id: number; x: number; y: number; dx: number; dy: number } | null = null;
  let thumb: { id: number; x: number; y: number; lx: number; ly: number; at: number; dy: number } | null = null;

  const down = (a: Action) => { for (const b of bindings) if (b.action === a) for (const k of b.keys) if (held.has(k)) return true; return false; };
  const fire = (a: Action) => { if (a === 'pull') pullEdge = true; else if (APP.includes(a)) for (const f of listeners) f(a as AppAction); };
  const look = (dx: number, dy: number) => {
    yaw = clamp(yaw + dx * lookSpeed, -LOOK_YAW, LOOK_YAW);
    pitch = clamp(pitch - dy * lookSpeed * (opts.invertY ? -1 : 1), -LOOK_PITCH, LOOK_PITCH);
    still = 0;
  };

  const typing = (e: Event) => { const t = e.target; return t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName)); };
  const onKeyDown = (e: KeyboardEvent) => {
    const a = map.get(e.code);
    if (!a || typing(e) || e.ctrlKey || e.metaKey || e.altKey) return;
    // leave buttons and links in the menus usable with the space bar
    if (e.target instanceof HTMLElement && e.target.closest('button, a, [role=button]') && !APP.includes(a)) return;
    e.preventDefault();
    device = 'keyboard';
    if (e.repeat) return;
    held.add(e.code);
    fire(a);
  };
  const onKeyUp = (e: KeyboardEvent) => { held.delete(e.code); };
  const clear = () => {
    held.clear();
    kx = ky = ks = kb = dragX = dragY = yaw = pitch = 0;
    pullEdge = dragging = false;
    stick = thumb = null;
  };

  const onMouseDown = (e: MouseEvent) => {
    if (e.button !== 0) return;
    dragging = true;
    dragX = dragY = 0;
    if (lock && document.pointerLockElement !== el) {
      // resolves or rejects depending on the browser; losing the lock only costs the endless mouse travel
      const p = el.requestPointerLock?.() as unknown as Promise<void> | undefined;
      p?.catch?.(() => undefined);
    }
  };
  const onMouseUp = (e: MouseEvent) => { if (e.button === 0) { dragging = false; dragX = dragY = 0; } };
  const onMouseMove = (e: MouseEvent) => {
    if (document.pointerLockElement !== el && !dragging) return;
    device = 'keyboard';
    if (dragging && phaseNow === 'canopy') { dragX = clamp(dragX + e.movementX / 170, -1, 1); dragY = clamp(dragY + e.movementY / 200, 0, 1); } else look(e.movementX, e.movementY);
  };

  const onTouchStart = (e: TouchEvent) => {
    e.preventDefault();
    device = 'touch';
    const r = el.getBoundingClientRect();
    for (const t of Array.from(e.changedTouches)) {
      if (t.clientX - r.left < r.width / 2) stick ??= { id: t.identifier, x: t.clientX, y: t.clientY, dx: 0, dy: 0 };
      else thumb ??= { id: t.identifier, x: t.clientX, y: t.clientY, lx: t.clientX, ly: t.clientY, at: e.timeStamp, dy: 0 };
    }
  };
  const onTouchMove = (e: TouchEvent) => {
    e.preventDefault();
    for (const t of Array.from(e.changedTouches)) {
      if (stick && t.identifier === stick.id) { stick.dx = (t.clientX - stick.x) / 64; stick.dy = (t.clientY - stick.y) / 64; }
      if (thumb && t.identifier === thumb.id) {
        thumb.dy = t.clientY - thumb.y;
        if (phaseNow !== 'canopy') look((t.clientX - thumb.lx) * 1.6, (t.clientY - thumb.ly) * 1.6);
        thumb.lx = t.clientX; thumb.ly = t.clientY;
      }
    }
  };
  const onTouchEnd = (e: TouchEvent) => {
    for (const t of Array.from(e.changedTouches)) {
      if (stick && t.identifier === stick.id) stick = null;
      if (thumb && t.identifier === thumb.id) {
        if (thumb.dy > 90 && e.timeStamp - thumb.at < 450) pullEdge = true; // a decisive swipe, not a look
        thumb = null;
      }
    }
  };
  const noMenu = (e: Event) => e.preventDefault();

  const off: (() => void)[] = [];
  const listen = (t: EventTarget, type: string, fn: (e: never) => void, o?: AddEventListenerOptions) => {
    t.addEventListener(type, fn as unknown as EventListener, o);
    off.push(() => t.removeEventListener(type, fn as unknown as EventListener, o));
  };
  listen(window, 'keydown', onKeyDown);
  listen(window, 'keyup', onKeyUp);
  listen(window, 'blur', clear);
  listen(el, 'mousedown', onMouseDown);
  listen(window, 'mouseup', onMouseUp);
  listen(window, 'mousemove', onMouseMove);
  listen(el, 'contextmenu', noMenu);
  listen(el, 'touchstart', onTouchStart, { passive: false });
  listen(el, 'touchmove', onTouchMove, { passive: false });
  listen(el, 'touchend', onTouchEnd);
  listen(el, 'touchcancel', onTouchEnd);

  let phaseNow: Phase = 'menu';

  function pad(): Gamepad | null {
    if (typeof navigator === 'undefined' || !navigator.getGamepads) return null;
    for (const p of navigator.getGamepads()) if (p && p.connected && p.mapping === 'standard') return p;
    return null;
  }

  return {
    input,
    get bindings() { return bindings; },
    get device() { return device; },
    onAction(fn) { listeners.add(fn); return () => { listeners.delete(fn); }; },
    rebind(action, keys) {
      for (const b of bindings) b.keys = b.action === action ? [...keys] : b.keys.filter((k) => !keys.includes(k));
      held.clear();
      index();
    },
    resetBindings() { bindings = defaults(); held.clear(); index(); },
    clear,
    dispose() {
      for (const f of off) f();
      listeners.clear();
      if (document.pointerLockElement === el) document.exitPointerLock();
    },

    update(dt, phase) {
      if (phase !== phaseNow) { dragX = dragY = 0; phaseNow = phase; }
      const canopy = phase === 'canopy';
      const n = (a: Action) => (down(a) ? 1 : 0);

      kx = slew(kx, n('right') - n('left'), canopy ? 2.4 : 3.2, 5, dt);
      ky = slew(ky, n('forward') - n('back'), 3.2, 5, dt);
      ks = slew(ks, n('slideRight') - n('slideLeft'), 3, 5, dt);
      // a flare is a firm, continuous stroke of about 0.6 s
      kb = slew(kb, Math.max(n('back'), n('pull')), 1.75, 3, dt);

      let x = soft(kx), y = soft(ky), slide = soft(ks), both = canopy ? kb : 0;
      let boost = down('boost') || (canopy && down('forward'));
      let tl = 0, tr = 0;

      // --- gamepad ---
      const p = pad();
      if (p) {
        const lx = shapeAxis(p.axes[0] ?? 0), ly = -shapeAxis(p.axes[1] ?? 0), rx = shapeAxis(p.axes[2] ?? 0), ry = shapeAxis(p.axes[3] ?? 0);
        const lt = p.buttons[6]?.value ?? 0, rt = p.buttons[7]?.value ?? 0;
        if (lx || ly || rx || ry || lt > 0.1 || rt > 0.1 || p.buttons.some((b) => b.pressed)) device = 'gamepad';
        x += lx; y += ly;
        if (canopy) { tl = shapeAxis(lt, 0.05, 1.2); tr = shapeAxis(rt, 0.05, 1.2); both = Math.max(both, -Math.min(0, ly)); } else slide += shapeAxis(rt, 0.05) - shapeAxis(lt, 0.05);
        if (p.buttons[4]?.pressed) boost = true;
        if (canopy && p.buttons[0]?.pressed) both = 1;
        if (rx || ry) look((rx * 2.4 * dt) / lookSpeed, (ry * 1.7 * dt) / lookSpeed);
        const edge = (i: number, a: Action) => { const d = !!p.buttons[i]?.pressed; if (d && !buttons[i]) fire(a); buttons[i] = d; };
        edge(0, 'pull'); edge(3, 'camera'); edge(9, 'pause'); edge(8, 'restart'); edge(12, 'hud');
      }

      // --- mouse toggles and touch ---
      if (canopy && dragging) { x += dragX; both = Math.max(both, dragY); }
      if (stick) {
        x += shapeAxis(stick.dx, 0.1, 1.3);
        if (!canopy) y += shapeAxis(-stick.dy, 0.14, 1.3);
        if (Math.hypot(stick.dx, stick.dy) > 1.45 && stick.dy < -0.8) boost = true;
      }
      if (canopy && thumb) both = Math.max(both, clamp((thumb.dy - 12) / 130));

      // free look drifts home when left alone, except while seated in the cabin
      still += dt;
      if (recenter > 0 && still > recenter && phase !== 'aircraft') { yaw = damp(yaw, 0, 1.1, dt); pitch = damp(pitch, 0, 1.1, dt); }

      input.x = clamp(x, -1, 1);
      input.y = canopy ? 0 : clamp(y, -1, 1);
      slide = clamp(slide, -1, 1);
      input.toggleL = canopy ? clamp(Math.max(both, tl, down('slideLeft') ? Math.abs(soft(ks)) : 0)) : Math.max(0, -slide);
      input.toggleR = canopy ? clamp(Math.max(both, tr, down('slideRight') ? Math.abs(soft(ks)) : 0)) : Math.max(0, slide);
      input.boost = boost;
      input.pull = pullEdge && !canopy;
      pullEdge = false;
      input.lookYaw = yaw;
      input.lookPitch = pitch;
      return input;
    },
  };
}
