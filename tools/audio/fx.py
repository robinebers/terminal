"""Effects: seamless loops, a sprite of one-shots, processed voices.   python tools/audio/fx.py loops_a|loops_b|shots|voices …
Recordings: see docs/research/licenses/audio.md. Everything else is synthesised here."""
import glob, json, sys
from dsp import *
F = lambda n: glob.glob(f'{SRC}/fx/*/{glob.escape(n)}*')[0]
R = lambda n, a, b, ch=1: load(F(n), a, b - a, ch)
def save(k, o): json.dump(o, open(f'{SRC}/build_{k}.json', 'w'), indent=1)
def lp_out(o, name, x, l=-23, kb=56, xf=1.5):
    y = loop(x, xf); y = limit(norm(y, l), -2); o[name] = encode(y, f'fx/{name}', kb, True); print(f'{name:14}{y.shape[1]/SR:6.1f}s {lufs(y):6.1f} LUFS', flush=True)
def loops():
    """the few loops every dive shares; the rest lives in worlds.py"""
    o = {}; lp_out(o, 'flutter_fast', wide(even(hp(R('R27-32', 1.5, 28), 90), .5), 12.5), kb=64, xf=.8); lp_out(o, 'flutter_slow', wide(hp(R('CASTLEFLAG', 98, 129), 110), 15), kb=64)
    lp_out(o, 'gear', wide(hp(R('R18-13', 14, 39), 120), 12), l=-26, kb=48); lp_out(o, 'crowd', wide(bp(R('MOVECrwd_Outdoor', 1, 41), 180, 5200), 18), kb=48, xf=2); save('loops', o)
def cuts(x, n, length, pre=.03, gap=None, a=.004, b=.06, skip=0):
    """the n loudest, separated events of a take"""
    e = np.convolve(np.abs(x), np.ones(480) / 480, 'same'); e[:int(skip * SR)] = 0; g = int((gap or length) * SR); out = []
    for _ in range(n):
        i = int(e.argmax()); w = e[max(0, i - int(.12 * SR)):i + 1]; j = i - len(w) + 1 + int(np.argmax(w > .25 * e[i])); s = max(0, j - int(pre * SR)); c = x[s:s + int(length * SR)]
        if len(c) > .7 * length * SR: out.append(pk(fade(c, a, b), -3))
        e[max(0, i - g):i + g] = 0
        if e.max() < 1e-4: break
    return out
T = lambda s: np.arange(int(s * SR)) / SR
def breath(kind, k):
    """turbulent airflow through a vocal tract (or a rubber mask with a demand valve)"""
    sec = dict(calm_in=1.35, calm_out=1.7, fast_in=.62, fast_out=.72, mask_in=1.5, mask_out=1.6, gasp=.42)[kind] * (1 + .12 * np.sin(k * 2.1)); t = T(sec); u = t / sec; into = kind.endswith('in') or kind == 'gasp'
    env = (np.sin(np.pi * np.clip(u, 0, 1) ** (.75 if into else .55)) ** 1.3) * (1 + .1 * lp(noise(sec, 70 + k), 9) / .02 * .02); r = noise(sec, 100 + k * 7 + len(kind)); y = 0
    forms = [(1500 + 90 * k, .9), (2700, .7), (4300, .5), (7000, .18)] if into else [(520 + 30 * k, 1.), (1250, .75), (2500, .3), (3900, .12)]
    for f, g in forms: y = y + g * bp(r, f * .8, f * 1.25)
    y = y + (.55 * lp(bp(r, 900, 9500, 1), 7000, 1) if into else .5 * lp(bp(r, 300, 5200, 1), 2600, 1))  # the breathy floor between the formants
    y = y * env
    if kind.startswith('mask'):
        y = bp(y, 260, 2600); d = int(.0021 * SR); z = np.array(y); z[d:] += .7 * y[:-d]; z[2 * d:] += .4 * y[:-2 * d]; y = peakeq(z, 820, 7, 2.2); y = y + .05 * np.std(y) * bp(noise(sec, 9 + k), 2500, 7000) * 6
        if into: c = bp(noise(.03, k), 700, 3000) * np.exp(-T(.03) / .004); y[1200:1200 + len(c)] += c / np.abs(c).max() * np.abs(y).max() * .8
    return pk(fade(y, .03, .08), -4)
def clicks(ts, f, dec=.004, sec=.4, seed=0):
    y = np.zeros(int(sec * SR))
    for i, a in enumerate(ts):
        c = bp(noise(.05, seed + i), f * .7, f * 1.4) * np.exp(-T(.05) / dec); s = int(a * SR); m = min(len(c), len(y) - s); y[s:s + m] += c[:m] / np.abs(c).max() * (.7 + .3 * np.cos(i * 2.3))
    return y
def tone(f, sec, a=.002, r=.006, shape=2.2): t = T(sec); return fade(np.tanh(shape * np.sin(2 * np.pi * f * t)) + .15 * np.sin(4 * np.pi * f * t), a, r)
def seq(parts):
    n = int(max(a * SR + len(x) for a, x in parts)) + 1; y = np.zeros(n)
    for a, x in parts: y[int(a * SR):int(a * SR) + len(x)] += x
    return y
def bell(f, sec, parts, seed=0): t = T(sec); return sum(g * np.sin(2 * np.pi * f * r * t + i) * np.exp(-t / (d * sec / 3)) for i, (r, g, d) in enumerate(parts))
def _th(s, f0, f1, d): return np.sin(2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-T(s) / .05)) / SR) * np.exp(-T(s) / d)
def ramp():
    th = _th
    # --- Hercules ramp: pump whine under load, two moves of the actuators, steel groaning, uplocks and the final stop ---
    n = int(9.6 * SR); t = np.arange(n) / SR; mv = np.clip(np.minimum((t - .15) / .5, (4.5 - t) / .5), 0, 1) + np.clip(np.minimum((t - 4.8) / .5, (9.05 - t) / .5), 0, 1); f = 372 * (1 - .07 * mv + .012 * np.sin(2 * np.pi * .8 * t)); ph = 2 * np.pi * np.cumsum(f) / SR; whine = (np.sin(ph) + .55 * np.sin(2 * ph + .4) + .3 * np.sin(3 * ph) + .22 * np.sin(5 * ph)) * (.25 + .75 * mv) * np.clip((9.4 - t) / .7, 0, 1) * np.clip(t / .3, 0, 1); flow = bp(noise(9.6, 77), 700, 3600)[:n] * mv
    doors = np.concatenate([R('G31-45', 1.6, 11), R('G31-45', 13, 22)]); groan = lp(hp(doors, 90), 2600)[:n]; groan = np.pad(groan, (0, n - len(groan))) * (.15 + .85 * mv); rum = lp(hp(R('G31-40', 2, 8), 60), 900); rum = np.resize(rum, n) * mv
    clunk = lambda k: pk(th(.6, 130, 48, .1), 0) + .5 * np.pad(clicks([.0, .03], 420 + 60 * k, .03, .3, 90 + k), (0, int(.6 * SR) - int(.3 * SR)))
    r = .16 * whine / np.abs(whine).max() + .10 * flow / np.abs(flow).max() + .7 * groan / np.abs(groan).max() + .35 * rum / np.abs(rum).max()
    for k, (at, g) in enumerate([(.02, .8), (4.55, .55), (4.8, .6), (9.0, 1.)]): c = clunk(k); i = int(at * SR); m = min(len(c), n - i); r[i:i + m] += g * c[:m]
    return pk(fade(r, .02, .3), -3)
def plates():
    th = _th
    met = cuts(hp(R('R10-56', .3, 7.1), 80), 6, .42, gap=.45); met = [np.pad(c, (0, max(0, int(.42 * SR) - len(c)))) for c in met]
    def plate(c, i): h = np.zeros(len(c)); w = pk(th(.3, 118 + 9 * i, 66, .06), 0); k = int(.03 * SR); h[k:k + len(w)] = w[:len(c) - k]; return pk(np.tanh(1.3 * (c + .5 * h)), -3)  # heel on a hollow steel plate
    return [plate(c, i) for i, c in enumerate(met)]
def shots():
    S = {}
    add = lambda n, xs: S.setdefault(n, []).extend(np.atleast_2d(x) for x in (xs if isinstance(xs, list) else [xs]))
    # --- footsteps ---
    add('step_rock', cuts(hp(R('R10-17', .5, 14), 110), 6, .3, gap=.28))
    # --- cloth, canopy, harness ---
    sn = cuts(hp(R('G39-19', 3.2, 16.6), 110), 4, 1.15, pre=.35, gap=1.5); add('chute_snap', sn)
    tarp = hp(R('R24-18', 4, 18.6), 100); add('whoosh', cuts(tarp, 5, .95, pre=.3, gap=1.2))
    cloth = hp(R('R26-10', 5, 90), 100); add('cloth', cuts(cloth, 6, .8, pre=.12, gap=1.5))
    infl = np.stack([sum(np.roll(np.pad(c, (0, int(2.6 * SR) - len(c))), int((.05 + .33 * i + .05 * j) * SR)) * (.45 + .09 * i) for i, c in enumerate(cuts(cloth, 7, .75, pre=.1, gap=1.3)[j:] + cuts(tarp, 2, .8, pre=.2, gap=2))) for j in (0, 1)]); add('inflate', pk(fade(infl, .02, .5), -2))
    rate = np.cumsum(np.diff(np.r_[0, np.sort((np.linspace(0, 1, 26) ** .62))])) * .62; add('line_stows', pk(clicks(rate, 1700, .006, .8, 40) + .5 * clicks(rate, 380, .012, .8, 80) + .35 * hp(np.pad(tarp[int(.4 * SR):int(1.2 * SR)], (0, 0))[:int(.8 * SR)], 500), -3))
    lea = hp(R('R26-20', 3, 25), 90); add('harness', cuts(lea, 5, 1.0, pre=.1, gap=1.6, b=.2)); add('gear', cuts(hp(R('R12-62', 7, 40), 200), 6, .5, pre=.05, gap=1.2))
    add('buckle', [pk(clicks([0.01, .045 + .01 * k], 2900 + 500 * k, .005, .22, k) + .5 * clicks([.012], 900, .01, .22, k + 9), -5) for k in range(4)]); z = T(.45); add('zip', pk(bp(noise(.45, 3), 1800, 7500) * (np.sin(2 * np.pi * np.cumsum(90 + 160 * z / .45) / SR) > .2) * np.hanning(len(z)) ** .5, -6))
    # --- body ---
    for k in ('calm_in', 'calm_out', 'fast_in', 'fast_out', 'mask_in', 'mask_out'): add(k, [breath(k, i) for i in range(4)])
    add('gasp', [breath('gasp', i) for i in range(2)]); hb = lp(R('HMNHart_Human_heartbeat_CS', 1, 28), 260); add('heart', cuts(hb, 3, .62, pre=.04, gap=.8, b=.15))
    # --- ground contact ---
    dirt = hp(R('R19-20', .3, 7.4), 70); thud = lambda s: pk(_th(.5, 95, 46, .09), 0) * .8; add('land_soft', [pk(seq([(0, .8 * thud(0)), (.01, .6 * c)]), -3) for c in cuts(dirt, 3, .6, gap=.7)])
    spl = hp(R('R23-45', .9, 8.2), 60); add('splash', cuts(spl, 2, 1.7, pre=.15, gap=2.5, b=.5))
    # --- life on the ground ---
    add('cheer', [pk(fade(bp(R('CRWDCheer_Small', 1, 7), 220, 7000), .15, 1.8), -4), pk(fade(bp(R('CRWDCheer_Outdoor', 26, 34), 220, 7000), .2, 2.5), -4)]); add('applause', pk(fade(hp(R('R07-07', 3, 11), 250), .3, 3), -6))
    # --- instruments: audible altimeter (piezo ≈ 2.9 / 4.1 kHz), radio, jump light, interface ---
    add('beep_breakoff', pk(seq([(i * .22, tone(2900, .11)) for i in range(4)]), -4)); add('beep_pull', pk(seq([(i * .11, tone(2900, .06)) for i in range(10)]), -4)); add('beep_hard', pk(seq([(i * .16, tone(4100 if i % 2 else 2900, .15)) for i in range(12)]), -3))
    add('squelch_on', pk(fade(bp(noise(.09, 21), 500, 3200), .002, .02), -8)); add('squelch_off', pk(fade(bp(noise(.19, 22), 500, 3600), .002, .03), -7)); add('light', pk(clicks([.01, .035], 1400, .006, .2, 31) + .25 * np.pad(tone(620, .12, .01, .05, 1), (400, int(.2 * SR) - 400 - int(.12 * SR))), -6))
    pl = lambda f, s, d: np.sin(2 * np.pi * f * T(s)) * np.exp(-T(s) / d) * (1 - np.exp(-T(s) / .002)) + .18 * np.sin(2 * np.pi * f * 2.76 * T(s)) * np.exp(-T(s) / (d * .3))
    air = lambda s, f, k: lp(hp(noise(s, k), f), f * 3) * np.hanning(int(s * SR))
    U = dict(hover=.5 * pl(1180, .16, .03), select=pk(seq([(0, pl(587, .5, .11)), (.045, .8 * pl(880, .5, .14))]), 0) + .0, back=seq([(0, pl(660, .35, .08)), (.04, .7 * pl(440, .4, .1))]), toggle=.7 * pl(980, .14, .022), start=seq([(0, pl(293.7, 1.6, .5)), (.05, .8 * pl(440, 1.6, .5)), (.1, .7 * pl(587.3, 1.7, .6)), (.0, .5 * pk(air(1.6, 700, 55), 0))]), error=seq([(0, pl(247, .3, .07)), (.12, pl(233, .35, .08))]), result=seq([(0, pl(440, 1.2, .4)), (.12, pl(587.3, 1.2, .4)), (.24, pl(880, 1.6, .5))]))
    for k, v in U.items(): add('ui_' + k, pk(fade(reverb(v, .9, 5000, .12, .01), .001, .05), -9))
    add('cloud', pk(fade(np.stack([lp(noise(1.6, 91), 900), lp(noise(1.6, 92), 900)]) * np.hanning(int(1.6 * SR)), .3, .6), -8))
    # --- life at Giza ---
    import worlds
    for q in ('palm', 'alps', 'canyon', 'everest', 'giza'): add('ui_site_' + q, worlds.signature(q))
    # sprite
    gap = np.zeros((1, int(.12 * SR))); M = {}; parts = [gap]; pos = gap.shape[1]
    for n, xs in S.items():
        for x in xs:
            y = x if x.shape[0] == 1 else x.mean(0, keepdims=True) * 1.25; y = y * min(1, .75 / np.abs(y).max()); M.setdefault(n, []).append([round(pos / SR, 5), round(y.shape[1] / SR, 4)]); parts += [y, gap]; pos += y.shape[1] + gap.shape[1]
    A = np.concatenate(parts, 1); m = encode(A, 'fx/shots', 72); m['s'] = M; save('shots', m); print(f"shots {len(S)} kinds, {sum(map(len, S.values()))} takes, {A.shape[1]/SR:.1f}s, peak {np.abs(A).max():.2f}")
def voice_chain(a, who, i, site):
    """studio take → raised voice in a cabin, or a radio"""
    room = bp(noise(.16, 300), 180, 5200) * np.exp(-T(.16) / .035); room /= np.sqrt((room ** 2).sum()); comp = lambda x, th, ra: x * np.maximum(1, (np.sqrt(lp(x ** 2, 14).clip(1e-9)) / th)) ** (1 / ra - 1)
    k = (sum(map(ord, i + site)) % 7 - 3) / 3; x = a / np.abs(a).max()
    if who in ('jumpmaster', 'loadmaster'):  # higher pitch, flat spectral tilt, drive, a tight metal room
        r = 1.075 + .015 * k + (.03 if i == 'go' else 0); x = resample_poly(x, 1000, int(1000 * r)); x = hp(x, 170, 2); x = shelf(x, 1500, 7); x = peakeq(x, 2700, 5, .9); x = comp(x, .12, 4); x = np.tanh(2.6 * x / np.abs(x).max()); x = lp(x, 8200); w = fftconvolve(x, room)[:len(x) + 6000]; x = np.pad(x, (0, len(w) - len(x))) + (.42 if who == 'loadmaster' else .32) * w
    else:
        lo, hi, dr = (330, 3500, 2.2) if who == 'pilot' else (350, 4300, 2.6); x = comp(x, .1, 5); x = bp(x, lo, hi, 3); x = shelf(x, 2300, 6 if 'flare' in i else 3); x = peakeq(x, 1900, 3, .8); x = np.tanh(dr * x / np.abs(x).max()); x = bp(x, lo * .9, hi * 1.1, 2); x = np.pad(x, (int(.12 * SR), int(.16 * SR)))
        st = bp(noise(len(x) / SR + .01, 400 + len(i)), lo, hi)[:len(x)]; st /= np.std(st); x = x / np.abs(x).max() + st * (.012 if who == 'pilot' else .024) * (1 + .5 * lp(noise(len(x) / SR + .01, 8), 5)[:len(x)] / .015 * .3)
        on = fade(bp(noise(.07, 500), 500, 3200), .001, .02); of = fade(bp(noise(.15, 501), 500, 3400), .001, .02); g = .2 if who == 'pilot' else .5; x[:len(on)] += g * on / np.abs(on).max(); x[-len(of):] += g * of / np.abs(of).max()
    return limit(norm(fade(x, .003, .03), -17), -1.5)[0]
def voices():
    C = json.load(open(f'{SRC}/cast.json')); per = {}
    for site, d in C.items():
        parts = [np.zeros(int(.1 * SR))]; pos = len(parts[0]); lines = {}
        for i, (text, who) in d.items():
            x = voice_chain(load(f'{SRC}/voice_raw/{site}/{i}.wav'), who, i, site); lines[i] = dict(o=round(pos / SR, 5), d=round(len(x) / SR, 4), who=who, text=text); parts += [x, np.zeros(int(.1 * SR))]; pos += len(x) + int(.1 * SR)
        m = encode(np.concatenate(parts), f'voice/{site}', 48, app='audio'); m['lines'] = lines; per[site] = m; print(site, f'{pos/SR:.1f}s', len(lines), 'lines', flush=True)
    save('voices', per)
if __name__ == '__main__':
    for a in sys.argv[1:]: globals()[a]()
