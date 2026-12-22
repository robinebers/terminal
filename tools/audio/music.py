"""Cuts, aligns, sweetens and masters the score.  python tools/audio/music.py palm|alps|canyon|everest|title …
   build  30 s before the exit + tail; the musical hit sits at exactly HIT seconds into the file (T0 below)
   fall   sparse pulse for freefall, starts on a bar after the hit      canopy  bloom + long loop      end  resolving close"""
import json, sys
from dsp import *
T0 = 30.5   # position of the hit inside build.ogg
G = f'{SRC}/music'; trk = lambda s, a, b: load(f'{G}/{s}/{s}.mp3', a, b - a, 2)
import score
# how the licensed backing track makes room for our layer: level, low shelf, high shelf; then our level against it (LU)
ROOM = dict(palm=(-1, -7, 0, 0.5), alps=(-1, 0, -1.5, 1.0), canyon=(-3, -2, -2, 2.0), everest=(-3, -2, -5, 2.5), giza=(-1, -4, -1, 1.0))
def blend(site, x, lay):
    lv, lo, hi, rel = ROOM[site]; b = np.stack([shelf(shelf(c, 130, lo, False), 3500, hi) for c in x]) * db(lv); n = min(b.shape[1], lay.shape[1]); y = b[:, :n] + lay[:, :n] * db(lufs(b) + rel - lufs(lay)); print(f'  {site}: backing {lufs(b):.1f}, ours {lufs(b) + rel:.1f}'); return y
def cue(site, name, src, a, b, fin=.02):
    """backing + our layer for a stretch of the track; the grid of the layer starts at a"""
    return fade(blend(site, trk(src, a, b), score.layer(site, name, b - a)), fin, 0)
def build(site, src, H, tail, rise_db=0, splice=None):
    """rise_db shapes the 30 s crescendo, splice = position of the bar the track continues from at the hit"""
    n = 30 * SR; x = trk(src, H - 30, H + (0 if splice else tail))
    if splice:
        y = trk(src, splice - .012, splice + tail); k = int(.012 * SR); w = np.linspace(0, np.pi / 2, k); a = x[:, :n]; a[:, -k:] = a[:, -k:] * np.cos(w) + y[:, :k] * np.sin(w); x = np.concatenate([a, y[:, k:]], 1)
        lay = np.concatenate([score.layer(site, 'build', 30.), score.PIECES[site]('fall', score.H[site]['build2']['chords'], tail)], 1); lay[:, n:] *= np.abs(lay[:, :n]).max() / (np.abs(lay[:, n:]).max() + 1e-9) * 1.4
    else: lay = score.layer(site, 'build', 30. + tail)
    t = np.arange(x.shape[1]) / SR - 30
    if site == 'everest': x = x * np.interp(t, [-7, -3.6, -.02, 0], [1, .004, 0, 1])  # everything stops; one breath of oxygen, then the exit
    x = blend(site, x, lay); t = t[:x.shape[1]]; pre, post = lufs(x[:, int(18 * SR):int((24 if site == 'everest' else 30) * SR)]), lufs(x[:, n:n + 8 * SR]); jump = max(0, 12 - (post - pre))  # the hit must stand at least 12 dB above what precedes it
    g = np.where(t < 0, -jump + rise_db * (t / 30), 0.) - 8 * np.exp(-((t + .2) / .2) ** 2) * (t < 0) - 5.5 * (1 - np.exp(-np.clip(t, 0, None) / 1.1)) - np.clip(t, 0, None) * .12  # a held breath, the hit, then it is torn away
    x = x * db(g); x = np.concatenate([np.zeros((2, int(.5 * SR))), x], 1); h = int(T0 * SR); ref = np.abs(x[:, h:h + 6 * SR]).max(); r = score.lead(site); x[:, h - r.shape[1]:h] += r * ref * dict(palm=.13, alps=.22, canyon=.16, everest=0, giza=.3)[site]
    b = score.hit(site); m = min(b.shape[1], x.shape[1] - h); x[:, h:h + m] += b[:, :m] * ref * 1.15; print(f'  pre {pre:.1f} post {post:.1f} added step {jump:.1f}'); return fade(x, .5, 4.5)
def xloop(x, a, b, xf):
    """intro + loop: bar b is cross-faded back into bar a (seconds). Returns audio ending at b and the loop start"""
    n = int(xf * SR); A, B = int(a * SR), int(b * SR); w = np.linspace(0, np.pi / 2, n); y = np.array(x[:, :B]); y[:, B - n:] = x[:, B - n:B] * np.cos(w) + x[:, A - n:A] * np.sin(w); return y, A / SR
def master(x, l, bass=0, air=0, ceil=-2.0):
    x = hp(x, 24); x = shelf(x, 110, bass, False) if bass else x; x = shelf(x, 9000, air) if air else x
    for _ in range(2): x = limit(norm(x, l), ceil)
    return x
ONLY = None
def put(site, name, x, l, kb, meta=None, **k):
    if ONLY and name not in ONLY: return json.load(open(f'{SRC}/build_music_{site}.json'))[name]
    y = master(x, l, **k); m = encode(y, f'music/{site}_{name}', kb); m.update(meta or {}); m['lufs'] = round(lufs(y), 2); m['tp'] = round(20 * np.log10(tpeak(y)), 2); print(f'{site} {name:7}{y.shape[1]/SR:7.1f}s  {m["lufs"]} LUFS  {m["tp"]} dBTP'); return m
def looped(site, name, x, a, b, xf, l, kb, bar, **k):
    y, s = xloop(x, a, b, xf); y = np.concatenate([y, y[:, int(s * SR):int((s + .3) * SR)]], 1)  # wrapped post-roll keeps the codec honest at the loop end
    return put(site, name, y, l, kb, dict(a=round(s, 5), b=round(b, 5), bar=bar), **k)
def site(s):
    o = {}
    if s == 'palm':
        H = 222.54; o['build'] = put(s, 'build', build(s, 'golden-hour', H, 13.5, rise_db=4), -15.5, 112, dict(hit=T0, bar=2.4), air=1)
        g = lambda k: H - k * 2.4
        o['fall'] = looped(s, 'fall', cue(s, 'fall', 'golden-hour', g(91), g(68), .4), 24, 52.8, 1.2, -21, 88, 2.4)
        o['canopy'] = looped(s, 'canopy', cue(s, 'canopy', 'golden-hour', g(69), g(-10), 1.2), 2.4 * 17, 2.4 * 78, 2.4, -16.5, 104, 2.4, air=1)
        o['end'] = put(s, 'end', fade(cue(s, 'end', 'golden-hour', g(-24), 323), 1.5, 3), -18, 96)
    if s == 'alps':
        H = 32.39; g = lambda k: H + k * 3.0
        o['build'] = put(s, 'build', build(s, 'wayfarer', H, 14, rise_db=3), -15.5, 112, dict(hit=T0, bar=3.0), air=1)
        o['fall'] = looped(s, 'fall', cue(s, 'fall', 'wayfarer', g(10), g(22.5), 1.5), 12, 36, 3, -21, 88, 3.0)
        o['canopy'] = looped(s, 'canopy', cue(s, 'canopy', 'wayfarer', g(21), g(54.5), 2), 18, 99, 3, -16.5, 104, 3.0, air=1)
        o['end'] = put(s, 'end', fade(cue(s, 'end', 'wayfarer', g(53), 222), 1.5, 3), -18, 96)
    if s == 'canyon':
        H = 32.748; b = 3.2
        o['build'] = put(s, 'build', build(s, 'patagonia', H, 14.4, rise_db=3, splice=77.542), -15.5, 112, dict(hit=T0, bar=b), bass=1)
        o['fall'] = looped(s, 'fall', cue(s, 'fall', 'patagonia', H, H + b * 14), b, b * 13, .8, -20.5, 88, b)
        o['canopy'] = looped(s, 'canopy', cue(s, 'canopy', 'amberlight', 30, 205, 1.0), 34, 168, 5, -16.5, 104, 2.878, air=1)
        o['end'] = put(s, 'end', fade(cue(s, 'end', 'amberlight', 250, 283), 2, 3), -18, 96)
    if s == 'everest':
        H = 240.711; g = lambda k: H - k * 3.0
        o['build'] = put(s, 'build', build(s, 'ascension', H, 14, rise_db=6), -15.5, 112, dict(hit=T0, bar=3.0), bass=1, air=1)
        o['fall'] = looped(s, 'fall', cue(s, 'fall', 'ascension', g(79), g(64), 1), 3, 42, 3, -21.5, 88, 3.0)
        o['canopy'] = looped(s, 'canopy', cue(s, 'canopy', 'last-and-first-light', 158, 325, 3), 66, 160, 5, -16.5, 104, 4)
        o['end'] = put(s, 'end', fade(cue(s, 'end', 'last-and-first-light', 420, 467), 2, 4), -18.5, 96)
    if s == 'giza':  # the track itself falls silent for 5.5 s before its hit: room for ready, set, go and the boots
        H = 126.942; g = lambda k: H - k * 2.0
        o['build'] = put(s, 'build', build(s, 'uprising', H, 14, rise_db=2), -15.5, 112, dict(hit=T0, bar=2.0), bass=1)
        o['fall'] = looped(s, 'fall', cue(s, 'fall', 'uprising', g(62), g(32), .6), 6, 58, 2, -21, 88, 2.0)
        o['canopy'] = looped(s, 'canopy', cue(s, 'canopy', 'memories-of-stone', 60, 264, 2.5), 46, 200, 6, -16.5, 104, 4, air=1)
        o['end'] = put(s, 'end', fade(cue(s, 'end', 'memories-of-stone', 286.5, 330), 1.5, 3), -18, 96)
    if s == 'title': o['title'] = looped(s, 'loop', fade(trk('cirrus', 1, 160), 1.5, 0), 22, 150, 6, -19, 96, 4)
    json.dump(o, open(f'{SRC}/build_music_{s}.json', 'w'), indent=1)
if __name__ == '__main__':
    for a in sys.argv[1:]:  # e.g. palm or palm:build,fall
        s, _, c = a.partition(':'); ONLY = c.split(',') if c else None; site(s)
