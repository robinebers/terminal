// node src/sim/controls.test.ts — the control layer against a minimal fake DOM.
const g = globalThis as any;
class FakeElement extends EventTarget {
  isContentEditable = false; tagName = 'CANVAS';
  closest() { return null; }
  getBoundingClientRect() { return { left: 0, top: 0, width: 800, height: 600 }; }
}
g.HTMLElement = FakeElement;
g.window = new EventTarget();
g.document = { pointerLockElement: null, exitPointerLock() {} };
let pads: any[] = [];
Object.defineProperty(g, 'navigator', { value: { getGamepads: () => pads }, configurable: true });
const { BINDINGS, createControls, keyLabel, shapeAxis } = await import('./controls.ts');

let bad = 0, good = 0;
const ok = (c: boolean, what: string) => { if (c) good++; else { bad++; console.log('  FAIL ' + what); } };
const ev = (target: EventTarget, type: string, props: object) => target.dispatchEvent(Object.assign(new Event(type, { cancelable: true }), props));
const key = (type: 'keydown' | 'keyup', code: string, more = {}) => ev(g.window, type, { code, ...more });
const el = new FakeElement();
const c = createControls(el as unknown as HTMLElement, { pointerLock: false });
const run = (s: number, phase: 'freefall' | 'canopy' | 'aircraft') => { let max = 0, last = c.input.x; for (let i = 0; i < s * 60; i++) { c.update(1 / 60, phase); max = Math.max(max, Math.abs(c.input.x - last)); last = c.input.x; } return max; };

key('keydown', 'KeyD');
const step = run(0.6, 'freefall');
ok(c.input.x === 1 && step < 0.12, `keys are eased: x ${c.input.x}, largest step ${step.toFixed(3)}`);
key('keyup', 'KeyD'); run(0.5, 'freefall');
ok(c.input.x === 0, 'keys release to exactly 0');
key('keydown', 'KeyE'); run(0.6, 'freefall');
ok(c.input.toggleR === 1 && c.input.toggleL === 0, 'E side-slides right');
key('keyup', 'KeyE'); run(0.5, 'freefall');
key('keydown', 'Space');
ok(c.update(1 / 60, 'freefall').pull && !c.update(1 / 60, 'freefall').pull, 'pull is a single edge');
key('keydown', 'Space', { repeat: true });
ok(!c.update(1 / 60, 'freefall').pull, 'auto-repeat does not pull again');
run(0.8, 'canopy');
ok(c.input.toggleL === 1 && c.input.toggleR === 1 && c.input.pull === false, 'space flares under canopy');
key('keyup', 'Space'); run(0.6, 'canopy');
key('keydown', 'KeyW'); run(0.1, 'canopy');
ok(c.input.boost && c.input.y === 0, 'W = front risers');
ev(g.window, 'blur', {}); run(0.1, 'canopy');
ok(!c.input.boost, 'losing focus drops held keys');

ev(el, 'mousedown', { button: 0 }); ev(g.window, 'mousemove', { movementX: 85, movementY: 100 }); run(0.05, 'canopy');
ok(Math.abs(c.input.x - 0.5) < 0.01 && Math.abs(c.input.toggleL - 0.5) < 0.01, 'mouse drag = toggles');
ev(g.window, 'mouseup', { button: 0 }); run(0.1, 'canopy');
ok(c.input.x === 0 && c.input.toggleL === 0, 'letting go lets the toggles up');
g.document.pointerLockElement = el; ev(g.window, 'mousemove', { movementX: 200, movementY: 0 }); c.update(1 / 60, 'freefall');
ok(c.input.lookYaw > 0.4, 'free look'); run(9, 'freefall');
ok(Math.abs(c.input.lookYaw) < 0.01, 'free look recentres');

const button = (value = 0) => ({ pressed: value > 0.5, value });
pads = [{ connected: true, mapping: 'standard', axes: [0.05, -1, 0, 0], buttons: Array.from({ length: 16 }, (_, i) => button(i === 7 ? 1 : 0)) }];
c.update(1 / 60, 'freefall');
ok(c.input.x === 0 && c.input.y === 1 && c.input.toggleR === 1 && c.device === 'gamepad', 'gamepad with dead zone');
pads = [];
let action = '';
c.onAction((a) => { action = a; });
key('keydown', 'KeyC'); ok(action === 'camera', 'app actions are reported');
c.rebind('camera', ['KeyD']); key('keydown', 'KeyD'); run(0.3, 'freefall');
ok(c.input.x === 0 && !c.bindings.find((b) => b.action === 'right')!.keys.includes('KeyD'), 'rebinding takes the key over');
ok(BINDINGS.find((b) => b.action === 'right')!.keys.includes('KeyD'), 'defaults stay untouched');
const touch = (type: string, id: number, x: number, y: number, t = 0) => { const e = Object.assign(new Event(type, { cancelable: true }), { changedTouches: [{ identifier: id, clientX: x, clientY: y }] }); Object.defineProperty(e, 'timeStamp', { value: t }); el.dispatchEvent(e); };
touch('touchstart', 1, 100, 300); touch('touchmove', 1, 164, 300); c.update(1 / 60, 'freefall');
ok(c.input.x === 1, 'left thumb steers');
touch('touchstart', 2, 700, 200, 0); touch('touchmove', 2, 700, 320, 200); touch('touchend', 2, 700, 320, 250);
ok(c.update(1 / 60, 'freefall').pull, 'swipe down pulls');
ok(keyLabel('KeyW') === 'W' && shapeAxis(0.1) === 0 && shapeAxis(-1) === -1, 'helpers');
c.dispose(); action = ''; key('keydown', 'KeyC'); ok(action === '', 'dispose removes listeners');
console.log(`controls: ${good} passed, ${bad} failed`);
if (bad) (g.process as { exitCode: number }).exitCode = 1;
export {};
