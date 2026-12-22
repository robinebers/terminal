"""The original layer of every dive: played on CC0 samples (VCSL, VSCO 2 CE) and on instruments modelled here, in the key and on the grid of the
backing track (harmony.json). layer(site, cue) → stereo array as long as the cue's source material; hit(site) → what the exit sounds like."""
import glob, json, re
from functools import lru_cache
from scipy.ndimage import gaussian_filter1d
from dsp import *
S = f'{SRC}/samples'; H = json.load(open(f'{SRC}/harmony.json')); PC = {n: i for i, n in enumerate('C C# D D# E F F# G G# A A# B'.split())}
TT = lambda s: np.arange(int(s * SR)) / SR
mt = lambda m: 440 * 2 ** ((m - 69) / 12)
rng = np.random.default_rng(2026)
# ------------------------------------------------------------------ sampler
def f0(x):
    x = x[int(.25 * SR):int(.75 * SR)]; x = x if len(x) > 9000 else np.pad(x, (0, 9000)); y = lp(x, 1800); c = fftconvolve(y, y[::-1])[len(y) - 1:]; a, b = int(SR / 1300), int(SR / 27); k = c[a:b] / (c[0] + 1e-9); m = k.max(); i = np.argmax(k > .93 * m) if m > 0 else 0
    while i + 1 < len(k) and k[i + 1] > k[i]: i += 1
    return SR / (a + i)
@lru_cache(None)
def bank(name):
    out = []
    for f in sorted(glob.glob(f'{S}/{name}/*.wav')):
        x = load(f); e = np.convolve(np.abs(x), np.ones(240) / 240, 'same'); i = int(np.argmax(e > .06 * e.max())); x = x[max(0, i - 200):]; m = re.search(r'_([A-G]#?)(-?\d)[_.]', f); note = None
        if m and name.startswith('tubular'): note = PC[m[1]] + 12 * (int(m[2]) + 2)  # bells have a strike note, not a fundamental
        elif m: q = 69 + 12 * np.log2(f0(x) / 440); pc = PC[m[1]]; note = pc + 12 * round((q - pc) / 12); cents = q - note; note = note + (cents if abs(cents) < .45 else 0)
        out.append((note, x / (np.abs(x).max() + 1e-9), f.split('/')[-1]))
    return out
def env(n, a, r): e = np.ones(n); i, j = min(n, max(1, int(a * SR))), min(n, max(1, int(r * SR))); e[:i] *= np.sin(np.linspace(0, np.pi / 2, i)) ** 2; e[n - j:] *= np.cos(np.linspace(0, np.pi / 2, j)) ** 2; return e
def warp(x, semis, n):
    """read x at a speed that follows a pitch curve (semitones, scalar or per output sample)"""
    s = np.broadcast_to(np.asarray(semis, float), (n,)); p = np.cumsum(2 ** (s / 12)); return np.interp(p, np.arange(len(x)), x, right=0)
def play(name, m, dur, a=.03, r=.25, bend=0., pick=None):
    """nearest sample, retuned; sustained past its length by cross-fading its own middle"""
    B = [b for b in bank(name) if b[0] is not None and (pick is None or pick in b[2])]; q = min(B, key=lambda b: abs(b[0] - m)); n = int(dur * SR); x = q[1]; ratio = 2 ** ((m - q[0]) / 12); need = int(n * ratio * 1.08) + 2000
    if len(x) < need:
        s0, s1 = int(.35 * len(x)), int(.72 * len(x)); seg = x[s0:s1]; k = min(len(seg) // 3, 9000); w = np.sin(np.linspace(0, np.pi / 2, k)); y = x[:s1].copy()
        while len(y) < need: y[-k:] = y[-k:] * np.cos(np.linspace(0, np.pi / 2, k)) + seg[:k] * w; y = np.concatenate([y, seg[k:]])
        x = y
    return warp(x, (m - q[0]) + np.asarray(bend), n) * env(n, a, r)
def hit1(name, pick='', k=0, tune=0., dur=None):
    B = [b for b in bank(name) if pick in b[2]]; x = B[k % len(B)][1]; n = int(len(x) / 2 ** (tune / 12)); y = warp(x, tune, n); y = y[:int(dur * SR)] if dur else y; return y * env(len(y), .0005, min(.2, len(y) / SR / 3))
def bowl(m, sec=9., seed=0, bright=1.):
    """hammered bronze bowl: inharmonic partials in slowly beating pairs"""
    t = TT(sec); f = mt(m); r = np.random.default_rng(seed); y = 0
    for k, (q, g, d) in enumerate([(1, 1, 1), (2.74, .62, .62), (5.18, .34 * bright, .38), (8.1, .16 * bright, .24), (11.5, .07 * bright, .15)]):
        b = .35 + .5 * r.random(); y = y + g * (np.sin(2 * np.pi * f * q * t) + .8 * np.sin(2 * np.pi * (f * q + b) * t + r.random() * 6)) * np.exp(-t / (sec * .32 * d))
    return y * env(len(t), .004, 1.) / 2.2
def string(m, sec, decay=.996, bright=.5, pos=.18, seed=0):
    """plucked string, Karplus-Strong with fractional delay"""
    n = int(sec * SR); P = SR / mt(m); d = P - .5; N = int(d); fr = d - N; r = np.random.default_rng(int(m * 100) + seed); b = lp(r.standard_normal(N + 2), 1200 + 9000 * bright, 1); k = max(1, int(pos * N)); b = b - np.r_[np.zeros(k), b[:-k]]; x = np.zeros(n); x[:len(b)] = b / np.abs(b).max(); a = np.zeros(N + 3); a[0] = 1; g = decay ** (110 / mt(m)); c = np.convolve([.5, .5], [1 - fr, fr]); a[N:N + 3] -= g * c; return lfilter([1.], a, x)
def oud(m, sec=1.6, seed=0, slide=0.):
    """two gut courses a hair apart, risha near the bridge, a bowl of a body"""
    n = int(sec * SR); t = TT(sec); y = string(m, sec * 1.2, .9945, .42, .13, seed) + .8 * string(m + .045, sec * 1.2, .9945, .38, .13, seed + 1); c = slide * np.exp(-t / .05) + .12 * np.exp(-t / .02); y = warp(y, c, n); y = hp(y, 75); y = peakeq(peakeq(peakeq(y, 118, 5, 1.6), 236, 4, 1.4), 520, 3, 1.); y = lp(y, 4200, 1); return y / (np.abs(y).max() + 1e-9) * env(n, .0008, .25)
def slide(ms, ds, sec, seed=0):
    """bottleneck on a resonator guitar: one long string whose pitch travels between the notes"""
    n = int(sec * SR); base = min(ms); p = np.zeros(n); i = 0
    for m, d in zip(ms, ds): j = min(n, i + int(d * SR)); p[i:j] = m - base; i = j
    p[i:] = ms[-1] - base; p = gaussian_filter1d(p, .045 * SR, mode='nearest'); t = TT(sec); vib = .28 * np.sin(2 * np.pi * 5.3 * t) * np.clip((t - .25) / .5, 0, 1); y = 0; at = 0.
    for m, d in zip(ms, ds):  # each note is picked again, softly
        q = string(base, sec * 2.6, .9978, .62, .09, seed + int(at * 100)); k = int(at * SR); y = y + np.r_[np.zeros(k), warp(q, (p + vib)[k:], n - k)] * (1 if at == 0 else .75); at += d
    y = hp(y, 110); y = peakeq(peakeq(peakeq(y, 290, 6, 2), 760, 6, 2.2), 1500, 4, 1.5); y = np.tanh(1.7 * y / (np.abs(y).max() + 1e-9)); return lp(y, 5200) * env(n, .001, .5)
def voices_(ms, sec, vowel='oo', breath=.0, n=6, seed=0):
    """choir: detuned glottal sources (or breath) through vowel formants"""
    F = dict(oo=[(300, 1, 60), (640, .35, 80), (2300, .05, 160)], ah=[(620, 1, 90), (1050, .7, 100), (2500, .16, 180)], oh=[(430, 1, 70), (820, .5, 90), (2400, .08, 170)])[vowel]; t = TT(sec); r = np.random.default_rng(seed); src = np.zeros((2, len(t)))
    for m in ms:
        for k in range(n):
            f = mt(m + r.normal(0, .07)) * (1 + .006 * np.sin(2 * np.pi * (4.6 + r.random()) * t + r.random() * 6) * np.clip(t / 1.5, 0, 1) + .003 * lp(r.standard_normal(len(t)), 2) / .01 * .1); ph = np.cumsum(f) / SR + r.random(); g = (2 * (ph % 1) - 1); g = lp(g, 1100, 1); src[k % 2] += g; src[1 - k % 2] += .45 * g
    if breath: src = src * (1 - breath) + breath * 6 * r.standard_normal(src.shape)
    y = sum(g * bp(src, f - b, f + b, 1) for f, g, b in F); return y / (np.abs(y).max() + 1e-9)
def saws(ms, sec, cut, seed=0):
    t = TT(sec); r = np.random.default_rng(seed); y = np.zeros((2, len(t)))
    for m in ms:
        for k in range(5): d = (k - 2) * .07; p = (mt(m + d) * t + r.random()) % 1; s = 2 * p - 1; w = .5 + (k - 2) * .2; y[0] += s * (1 - w); y[1] += s * w
    return np.stack([lp(lp(c, cut), cut * 1.6) for c in y]) / (len(ms) * 2.2)
# ------------------------------------------------------------------ mixing desk
class Desk:
    def __init__(s, sec): s.n = int(sec * SR); s.b = {}
    def put(s, x, t, g=1., pan=0., bus='dry'):
        x = np.atleast_2d(x); x = np.stack([x[0] * np.cos((pan + 1) * np.pi / 4), x[0] * np.sin((pan + 1) * np.pi / 4)]) * 1.2 if x.shape[0] == 1 else x; i = int(t * SR); b = s.b.setdefault(bus, np.zeros((2, s.n))); j = max(0, -i); i = max(0, i); m = min(x.shape[1] - j, s.n - i)
        if m > 0: b[:, i:i + m] += g * x[:, j:j + m]
    def out(s, fx=None):
        y = np.zeros((2, s.n))
        for k, b in s.b.items(): z = (fx or {}).get(k, lambda q: q)(b); y += z[:, :s.n]
        return y
def echo(x, times, gains, cut):
    y = np.array(x)
    for k, (t, g) in enumerate(zip(times, gains)): n = int(t * SR); z = lp(x[::-1] if k % 2 == 0 else x, cut / (1 + .5 * k)); y[:, n:] += g * z[:, :-n]
    return y
def chord_at(C, t):
    for a, b, r, q, *_ in C:
        if a <= t < b: return r, q
    return C[-1][2], C[-1][3]
tones = lambda r, q: [r, r + (3 if q == 'm' else 4), r + 7]
def snap(m, r, q, extra=()):
    """nearest chord tone to a wished-for pitch"""
    c = [(x % 12) for x in tones(r, q)] + [e % 12 for e in extra]; return min((n for n in range(int(m) - 7, int(m) + 8) if n % 12 in c), key=lambda n: (abs(n - m), n))
def near(pc, lo): return lo + (pc - lo) % 12
# ------------------------------------------------------------------ the five pieces
def palm(cue, C, L):
    """100 bpm. Deep pulse, pumping pad, maqsum on darbuka and riq, an oud that answers itself"""
    d = Desk(L); B, bar = .6, 2.4; nb = int(np.ceil(L / bar)); dum, tek, ka = (lambda k: hit1('darbuka', f'Darbuka_1_hit_vl{1 + k % 2}', k)), (lambda k: hit1('darbuka', 'Darbuka_3_hit_vl2', k)), (lambda k: hit1('darbuka', 'Darbuka_4_hit_vl1', k)); fig = [(0, 0), (.75, 7), (1.5, 12), (2, 10), (2.5, 7), (3, 3), (3.5, 5)]; fig2 = [(0, 12), (.5, 15), (1, 12), (1.75, 7), (2.5, 5), (3, 7)]
    inten = lambda t: dict(build=np.clip((t + 2) / 26, 0, 1) if t < 30 else 1., fall=.45, canopy=.55 + .3 * np.clip((t - 60) / 90, 0, 1), end=.25 * np.clip(1 - t / 24, 0, 1))[cue]
    for k in range(nb):
        t = k * bar; r, q = chord_at(C, t + .3); I = inten(t); last = cue == 'build' and 27.4 < t < 30
        for s in range(8):
            if last and s > 5: break
            m = near(r, 29); n = int(.29 * SR); u = np.arange(n) / SR; ph = 2 * np.pi * np.cumsum(mt(m) * (1 + .9 * np.exp(-u / .012))) / SR; g = [1, .55, .75, .5, .95, .55, .8, .65][s]; d.put(np.tanh(2.2 * np.sin(ph)) * np.exp(-u / .13) * env(n, .003, .05), t + s * B / 2, .62 * g * (.45 + .55 * I), 0, 'sub')
        if I > .02: pad = saws([near(x, 53) for x in tones(r, q)] + [near(r, 65)], bar + .25, 500 + 1500 * I, k); pump = 1 - .72 * np.exp(-((np.arange(pad.shape[1]) / SR) % B) / .16); d.put(pad * pump * env(pad.shape[1], .06, .22), t, .5, 0, 'pad')
        if (cue != 'end') and I > .34:
            for s, x in enumerate('D.tkT.t.D.tkT.kt' if I > .6 else 'D...T...D.t.T...'):
                if last and s > 11: break
                if x != '.': d.put({'D': dum, 'T': tek, 't': ka, 'k': ka}[x](k + s), t + s * B / 4 + rng.normal(0, .004), dict(D=1., T=.8, t=.36, k=.3)[x] * (.5 + .5 * I), .16 if x in 'tk' else -.05, 'drum')
        if I > .2 and not last:
            for s in range(16):
                if cue == 'end' and s % 4: continue
                d.put(hit1('riq', 'Shake' if s % 4 else 'Hit_v1', s, 2, .16), t + s * B / 4 + rng.normal(0, .005), (.30 if s % 4 == 2 else .13) * (.5 + .5 * I), .45, 'drum')
        oudOn = dict(build=t >= 11.9 and not last, fall=k % 4 in (0, 1), canopy=True, end=True)[cue]
        if oudOn:
            for b, iv in (fig if (k % 4) < 2 else fig2 if k % 4 == 2 else fig[:4]):
                m = snap(50 + iv, r, q, (r + 2, r + 10) if b % 1 else ()); d.put(oud(m, 1.5, k * 7 + int(b * 4), -.6 if b in (0, 1.5) else 0), t + b * B + rng.normal(0, .006), .72 * (1 if b == 0 else .78), -.22, 'oud')
                if cue == 'build' and t >= 30 and b == 1.5: [d.put(oud(m + 12, .4, j), t + b * B + j * B / 8, .34, .3, 'oud') for j in range(6)]
    return d.out(dict(drum=lambda x: reverb(x, .7, 6000, .10), oud=lambda x: reverb(echo(x, [.45, .9], [.24, .10], 2600), 1.6, 4200, .16), pad=lambda x: reverb(x, 1.8, 5000, .15)))
def alps(cue, C, L):
    """80 bpm. Alphorn over the valley and the mountain answering, strings that open like a view; bells, no drums"""
    d = Desk(L); bar = 3.; nb = int(np.ceil(L / bar)); calls = [[(0, 0, .9), (.9, 7, .8), (1.7, 12, 2.6)], [(0, 12, .7), (.7, 16, .7), (1.4, 19, 1.1), (2.5, 16, 2.4)], [(0, 7, 1.2), (1.2, 12, 2.8)], [(0, 19, .8), (.8, 16, .7), (1.5, 12, .8), (2.3, 7, 2.4)]]
    inten = lambda t: dict(build=.25 + .75 * np.clip(t / 30, 0, 1), fall=.4, canopy=.6 + .3 * np.sin(np.pi * np.clip(t / 100, 0, 1)), end=.5)[cue]
    for k in range(nb):
        t = k * bar; r, q = chord_at(C, t + .5); I = inten(t); sec = bar + 1.1; sw = lambda n: .55 + .45 * np.sin(np.pi * np.linspace(0, 1, n)) ** 1.2
        for name, m, p, g in (('celli', near(r, 45), .35, .55), ('violas', near(tones(r, q)[2], 52), .15, .42), ('violins', near(tones(r, q)[1], 64), -.4, .5), ('violins', near(r, 74), -.55, .38 * (I > .5))):
            if g: x = play(name, m, sec, .7, .9); d.put(x * sw(len(x)), t - .15, g * I, p, 'str')
        if k % (2 if cue in ('build', 'canopy') else 3) == 0 and not (cue == 'build' and 24 < t < 30):
            for dt, iv, dur in calls[(k // 2) % 4]:
                m = snap(near(r, 50) + iv, r, q); u = TT(dur + .35); b = -1.3 * np.exp(-u / .045) + .10 * np.sin(2 * np.pi * 4.7 * u) * np.clip((u - .6) / .8, 0, 1); x = play('horn', m, dur + .35, .05, .35, b, '_v2_'); d.put(lp(x, 2100), t + dt, .95 * (.6 + .4 * I), -.35, 'alp')
        if k % 4 == 1: d.put(play('tubular', near(r, 62), 5.5, .002, 2.5), t, .32, .6, 'bell')
        if cue != 'build' or t < 21:
            for j in range(3): m = near(tones(r, q)[j % 3], 79); d.put(hit1('cowbell', 'Normal', j, 0) * .8, t + rng.random() * bar, .10 + .08 * rng.random(), rng.random() * 1.6 - .8, 'cow')
    valley = lambda x: reverb(echo(x, [1.28, 2.35, 3.6], [.42, .22, .10], 1500), 4.2, 2600, .3, .06)
    return d.out(dict(alp=valley, str=lambda x: reverb(x, 2.4, 5200, .2), bell=lambda x: reverb(lp(x, 2600), 4.5, 1900, .5), cow=lambda x: reverb(lp(x, 4200), 2.8, 2800, .5)))
def canyon(cue, C, L):
    """75 pulses a minute in bars of four, every other bar left empty. Bottleneck, two toms, bowed metal"""
    d = Desk(L); bar = 3.2; B = .8; grid = [c[0] for c in C] if cue in ('canopy', 'end') else [k * bar for k in range(int(np.ceil(L / bar)))]; licks = [([0, 3, 0], [.35, .5, 1.7]), ([7, 5, 3, 0], [.3, .3, .5, 1.9]), ([12, 10, 7], [.5, .3, 2.0]), ([0, -2, 0, 5], [.5, .3, .4, 1.6])]
    for k, t in enumerate(grid):
        r, q = chord_at(C, t + .3); late = cue == 'build' and 25 < t < 30; I = np.clip(t / 30, .15, 1) if cue == 'build' else .7
        if k % 2 == 0 and not late:
            iv, ds = licks[(k // 2) % 4]; ms = [snap(near(r, 50) + i, r, q, (r + 10,)) for i in iv]; ms = [ms[0] - 2] + ms if k % 4 == 0 else ms; ds = [.12] + ds if k % 4 == 0 else ds; d.put(slide(ms, ds, 4.6, k), t + .05, .95 * (.55 + .45 * I), -.3, 'gtr')
        if k % 2 == 1 or cue == 'fall':
            m = near(r, 46); [d.put(play('strum', near(x, 50), 2.6, .001, .8), t + .03 * j, .26, .35, 'gtr') for j, x in enumerate(tones(r, q))] if cue != 'fall' else None
        pat = dict(build=[(0, .9, 1), (2.5, .5, 2), (3, .7, 1)], fall=[(0, .9, 1), (1.5, .35, 2), (2.5, .5, 2), (3, .6, 1)], canopy=[(0, .4, 1)], end=[])[cue]
        for b, g, w in pat:
            if (late and b > 0) or (k % 2 and cue != 'fall'): continue
            d.put(hit1('tom', 'TomL' if w == 1 else 'TomH', k, -5 if w == 1 else -3), t + b * B + rng.normal(0, .006), g * (.5 + .6 * I), -.1 if w == 1 else .3, 'tom'); d.put(hit1('bassdrum', 'hit_mp1', 0, -2, 1.4), t + b * B, .5 * g * I, 0, 'tom') if w == 1 else None
        if k % 3 == 1: x = play('vibow', near(tones(r, q)[2], 57), 6.5, 1.8, 2.8); d.put(x, t - .5, .34, .55, 'metal'); d.put(lp(hit1('cymbow', ['bow_13', 'bow_17', 'bow_7'][k % 3], 0, -7), 3800), t + .4, .15, -.6, 'metal')
    return d.out(dict(gtr=lambda x: reverb(echo(x, [.41], [.20], 2300), 2.6, 2100, .17, .05), tom=lambda x: reverb(x, 1.9, 1500, .16), metal=lambda x: reverb(x, 4, 3000, .4)))
def everest(cue, C, L):
    """No pulse at all. Bowls, long horns from a monastery roof, a choir that is mostly breath; it stops before the exit"""
    d = Desk(L); hold = 24.6 if cue == 'build' else 1e9; root = 1; t = 0.; k = 0; seq = [0, 7, 12, 7, 3, 12, 5, 7]
    while t < L:
        r, q = chord_at(C, t + .5) if cue in ('build', 'fall') else (root, 'm'); 
        if not (hold < t < 30): m = snap(49 + seq[k % 8], r, q); x = bowl(m, 10, k, .8); d.put(x, t, .55, .5 * np.sin(k * 2.4), 'bowl'); d.put(play('glass', snap(73 + seq[(k + 3) % 8] % 7, r, q), 7, 2.2, 3.), t + 1.6, .16, -.5 * np.sin(k * 2.4), 'bowl')
        t += [4.6, 6.2, 5.4, 7.6][k % 4] * (.8 if cue == 'fall' else 1); k += 1
    for j, t in enumerate(np.arange(1.5 if cue != 'fall' else 4, L, 17.5 if cue != 'build' else 12.5)):
        if hold - 7 < t < 30: continue
        r, _ = chord_at(C, t + 3); m = near(r, 25 if j % 2 else 30); dur = 8.5; u = TT(dur); w = .10 * np.sin(2 * np.pi * .23 * u) - 1.2 * np.exp(-u / .35) - .9 * np.clip((u - dur + 1.2) / 1.2, 0, 1) ** 2; a = play('tuba', m, dur, 1.1, 2.2, w); b = play('trombone', m + 12.06, dur, 1.6, 2.4, w * .8); growl = 1 + .25 * np.sin(2 * np.pi * 11 * u) * np.clip(u / 2, 0, 1); d.put(lp(a * growl, 700), t, .85, -.3, 'horn'); d.put(lp(b * growl, 1100), t + .12, .42, .35, 'horn')
    t = 0.; j = 0
    while t < L:
        r, q = chord_at(C, t + 2) if cue in ('build', 'fall') else (root, 'm')
        if not (hold - 8 < t < 29.5): c = voices_([near(r, 49), near(tones(r, q)[2], 49), near(tones(r, q)[1], 61)], 9., 'oo' if j % 2 else 'ah', .55, 4, j); d.put(c * env(c.shape[1], 3., 3.4), t, .5, 0, 'air')
        t += 6.; j += 1
    for j in range(int(L / 9)):
        t = 3 + j * 9 + rng.random() * 4
        if not (hold < t < 31): d.put(hit1('handbell', '', j, 0), t, .12, rng.random() - .5, 'bowl')
    huge = lambda x: reverb(x, 7.5, 3000, .42, .08)
    y = d.out(dict(bowl=huge, horn=lambda x: reverb(echo(x, [1.7], [.22], 700), 6, 900, .4, .1), air=huge))
    if cue == 'build': n = y.shape[1]; g = np.ones(n); a, b, c = int(24.6 * SR), int(27.2 * SR), int(30 * SR); g[a:b] = np.linspace(1, .0, b - a) ** 1.5; g[b:c] = 0; y = y * g
    return y
def giza(cue, C, L):
    """120 to the minute felt in slow bars of two seconds. Frame drums, a reed that bends into its notes, men's voices under everything"""
    d = Desk(L); bar = 2.; free = cue in ('canopy', 'end'); nb = int(np.ceil(L / bar)); inten = lambda t: dict(build=np.clip(t / 24, .12, 1) if t < 30 else 1., fall=.5, canopy=.3, end=.0)[cue]
    for k in range(nb):
        t = k * bar; I = inten(t); quiet = cue == 'build' and 24 <= t < 30
        if quiet: [d.put(hit1('giant', 'hit_p_1', 0, -4), t + b, .5 * g, 0, 'drum') for b, g in ((0, .8), (1.0, .5))]; continue
        if free and k % 4: continue
        for b, g, w in ([(0, 1, 'G'), (.75, .5, 'L'), (1, .7, 'L'), (1.5, .55, 'S'), (1.75, .4, 'S')] if I > .4 else [(0, .9, 'G'), (1.25, .35, 'L')]):
            x = hit1('giant', 'Mallet_hit_f' if I > .7 else 'Hand_hit_mp', k, -4) if w == 'G' else hit1('frame', 'HDrumL_Hit_v' if w == 'L' else 'HDrumS_Hit_v', k + int(b * 4), -4 if w == 'L' else -1); d.put(x, t + b + rng.normal(0, .005), g * (.45 + .75 * I), dict(G=0, L=-.35, S=.4)[w], 'drum')
            if I > .6 and w != 'G': d.put(hit1('frame', 'HDrumL_Hit_v2', k, -6), t + b + .018, .5 * g * I, .5, 'drum')
    # the reed: one long phrase, a rest as long again
    phr = [[(7, 1.4), (8, .35), (7, 1.0), (5, .5), (3, 2.2)], [(12, 1.2), (10, .5), (8, .5), (7, 2.6)], [(3, .8), (5, .6), (7, 2.4), (5, .4), (3, .4), (0, 2.2)], [(7, .6), (10, 1.0), (12, 2.6), (10, .4), (7, 1.6)]]; t = dict(build=6., fall=2., canopy=5., end=1.)[cue]; k = 0
    while t < L - 4:
        P = phr[k % 4]; dur = sum(p[1] for p in P) + .8
        if not (cue == 'build' and t + dur > 24.2 and t < 30):
            n = int(dur * SR); c = np.zeros(n); i = 0; ms = []
            for iv, dd in P: r, q = chord_at(C, t + i / SR); m = snap(50 + iv, r, q, (2, 9) if dd < .7 else ()); ms.append(m); c[i:i + int(dd * SR)] = m; i += int(dd * SR)
            c[i:] = ms[-1]; c = gaussian_filter1d(c, .055 * SR, mode='nearest'); u = TT(dur); c = c + .22 * np.sin(2 * np.pi * 5.1 * u) * np.clip(np.sin(np.pi * u / dur) * 1.3 - .35, 0, 1) - .7 * np.exp(-u / .12); m0 = int(np.median(ms)); x = play('sax', m0, dur, .16, .7, c - m0); x = lp(x, 1500, 1); x = peakeq(peakeq(x, 620, 6, 1.2), 1150, 3, 1.4); br = bp(noise(dur, k + 5), 700, 2600)[:n]; x = x / (np.abs(x).max() + 1e-9) + .06 * br / np.abs(br).max() * np.abs(sosfiltfilt(butter(1, 8, 'low', fs=SR, output='sos'), np.abs(x))) / (np.abs(x).max() + 1e-9) * 2; d.put(x * env(n, .16, .7), t, .95, -.12, 'reed')
        t += dur * (1.75 if cue != 'canopy' else 2.1); k += 1
    t = 0.; j = 0
    while t < L:
        r, q = chord_at(C, t + 1.5)
        if not (cue == 'build' and 21 < t < 29.5): c = voices_([near(r, 38), near(tones(r, q)[2], 40), near(r, 50)], 7., 'oh' if j % 2 else 'oo', .06, 5, j); d.put(c * env(c.shape[1], 1.6, 2.4), t, .62, 0, 'men')
        t += 4.8; j += 1
    hall = lambda x: reverb(x, 3.6, 2200, .24, .035)
    return d.out(dict(drum=lambda x: reverb(x, 2.4, 1800, .2), reed=lambda x: reverb(echo(x, [.52], [.16], 1800), 4.2, 2800, .3), men=hall))
PIECES = dict(palm=palm, alps=alps, canyon=canyon, everest=everest, giza=giza)
def layer(site, cue, sec): h = H[site][cue]; y = PIECES[site](cue, h['chords'], sec); return y / (np.abs(y).max() + 1e-9)
def hit(site):
    """the exit itself; onset at sample 0"""
    d = Desk(6.); r, q = chord_at(H[site]['build2' if site == 'canyon' else 'build']['chords'], .5 if site == 'canyon' else 30.3); t = TT(4.5)
    if site == 'palm':  # sub drop
        ph = 2 * np.pi * np.cumsum(mt(near(r, 24)) * (1 + 2.4 * np.exp(-t / .11) + .6 * np.exp(-t / .5))) / SR; d.put(np.tanh(2.4 * np.sin(ph)) * np.exp(-t / 1.5) * env(len(t), .001, 1), 0, 1.25); d.put(hit1('darbuka', 'Darbuka_1_hit_vl2', 0, -7), 0, .8); a = hp(noise(3, 4, 2), 1500) * np.exp(-TT(3) / .5); d.put(lp(a / np.abs(a).max(), 9000), 0, .22); d.put(saws([near(x, 53) for x in tones(r, q)], 3, 2600) * env(3 * SR, .002, 2.4), 0, .5)
    if site == 'alps':  # horns, timpani, bell
        for m, p in ((near(r, 41), 0), (near(r, 53), -.4), (near(tones(r, q)[2], 53), .1), (near(tones(r, q)[1], 60), .4), (near(r, 65), -.2)): d.put(play('horn', m, 4.2, .012, 2.4, 0, '_v3_'), 0, .5, p)
        d.put(hit1('timpani', 'Timpani2_Hit_v4', 0, 0), 0, 1.); d.put(play('tuba', near(r, 29), 3.5, .01, 2, 0, '_v3_'), 0, .5); d.put(play('tubularf', near(r, 62), 5, .001, 3), 0, .4, .5); d.b['dry'] = reverb(echo(d.b['dry'], [1.28], [.2], 1500), 3.8, 4000, .3)[:, :d.n]
    if site == 'canyon':  # toms falling over each other, struck iron
        for k, (a, n, u, g) in enumerate([(0, 'TomL', -7, 1), (.004, 'TomH', -6, .8), (.05, 'TomL', -9, .7), (.11, 'TomH', -8, .55), (.19, 'TomL', -10, .6)]): d.put(hit1('tom', n + '_HitM_v4', k, u), a, g, [0, -.6, .5, .7, -.4][k])
        d.put(hit1('bassdrum', 'hit_ff', 0, -3), 0, .9); d.put(hit1('anvil', '', 1, -9), .002, .26, .3); d.put(slide([near(r, 50), near(r, 38)], [.5, 3], 4, 3), .02, .55, -.3); d.b['dry'] = reverb(d.b['dry'], 2.8, 1900, .28)[:, :d.n]
    if site == 'everest':  # one bowl the size of a valley, and the ground under it
        d.put(bowl(near(r, 37), 6, 3, 1.2), 0, 1.); d.put(bowl(near(r, 49), 6, 4), .003, .6, .3); g = hit1('gong', 'gong_f', 0, -5); d.put(g, 0, .8); s = np.sin(2 * np.pi * np.cumsum(mt(near(r, 25)) * (1 + .25 * np.exp(-t / .2))) / SR) * np.exp(-t / 2.2) * env(len(t), .002, 1.5); d.put(s, 0, 1.2); d.b['dry'] = reverb(d.b['dry'], 7, 2600, .34, .05)[:, :d.n]
    if site == 'giza':  # every drum, then the brass standing on it
        for k in range(7): d.put(hit1('giant' if k % 2 else 'frame', ['HDrumL_Hit_v3', 'Mallet_hit_ff'][k % 2], k, -4 - k % 3), [0, .001, .006, .012, .017, .024, .031][k], .8, np.sin(k * 2.1) * .7)
        d.put(hit1('bassdrum', 'hit_ff', 0, -4), 0, 1.)
        for n, m, p in (('trombone', near(r, 38), -.3), ('trombone', near(tones(r, q)[2], 40), .3), ('tuba', near(r, 26), 0), ('horn', near(r, 50), .5), ('horn', near(tones(r, q)[1], 52), -.5)): d.put(play(n, m, 4.5, .02, 2.2, 0, '_v3_'), 0, .5, p)
        d.b['dry'] = reverb(d.b['dry'], 3.2, 2600, .24)[:, :d.n]
    y = d.out(); e = np.convolve(np.abs(y).max(0), np.ones(96) / 96, 'same'); k = min(int(.04 * SR), int(np.argmax(e > .3 * e[:int(.15 * SR)].max()))); y = np.pad(y[:, k:], ((0, 0), (0, k))); y[:, :24] *= np.linspace(0, 1, 24); return y / np.abs(y).max()  # begins with its attack
def lead(site):
    """what draws you to the exit: the last seconds before the hit; its end is the hit"""
    n = int(5.2 * SR); t = np.linspace(0, 1, n); y = np.zeros((2, n))
    if site == 'palm':
        r = noise(5.2, 9, 2); K = 24; w = n // K
        for i in range(K): c = 300 * 22 ** ((i + .5) / K); s = slice(max(0, i * w - w // 2), min(n, (i + 1) * w + w // 2)); seg = bp(r, c * .6, min(c * 1.7, 15000), 1)[:, s]; y[:, s] += seg * np.hanning(seg.shape[1])
        y *= t ** 3.2; y[:, -int(.35 * SR):] = 0
    if site == 'alps': x = hit1('timproll', 'Timpani2', 0, 0); x = np.resize(x[:int(3.5 * SR)], n) * t ** 2.4; y += x * .8; c = hit1('cymbow', 'cresc_4s', 0, 0); c = c[:int(4.2 * SR)]; y[:, -len(c):] += .3 * c
    if site == 'canyon': c = hit1('cymbow', 'bow_17', 0, -5); m = min(len(c), n); y[:, -m:] += c[:m] * np.linspace(0, 1, m) ** 2 * .8; y[:, -int(.8 * SR):] *= np.linspace(1, 0, int(.8 * SR))
    if site == 'giza':  # brass swelling under the sprint
        k = int(2.2 * SR); r, q = chord_at(H['giza']['build']['chords'], 30.3); b = sum(play(a, m, 2.2, 1.9, .03) for a, m in (('trombone', near(r, 38)), ('horn', near(tones(r, q)[2], 45)), ('tuba', near(r, 26)))); y[:, -k:] += b[:k] * np.linspace(0, 1, k) ** 2.2
    m = np.abs(y).max(); y = y / m if m > 0 else y; y[:, -int(.02 * SR):] *= np.linspace(1, 0, int(.02 * SR)); return y
