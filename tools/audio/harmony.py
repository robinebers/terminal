"""Chords and phrase boundaries of the source material of every cue → assets_src/audio/harmony.json  (times in seconds of the SOURCE track)"""
import json, sys
from dsp import *
from scipy.signal import stft
N = 'C C# D D# E F F# G G# A A# B'.split()
# cue: track, from, to, chord window (bar length or None = free)
CUES = {'palm': [('build', 'golden-hour', 192.54, 236, 2.4), ('fall', 'golden-hour', 4.14, 59.34, 2.4), ('canopy', 'golden-hour', 56.94, 246.54, 2.4), ('end', 'golden-hour', 280.14, 323, 2.4)],
 'alps': [('build', 'wayfarer', 2.39, 46.4, 3.0), ('fall', 'wayfarer', 62.39, 99.89, 3.0), ('canopy', 'wayfarer', 95.39, 195.89, 3.0), ('end', 'wayfarer', 191.39, 222, 3.0)],
 'canyon': [('build', 'patagonia', 2.748, 32.748, 3.2), ('build2', 'patagonia', 77.542, 92, 3.2), ('fall', 'patagonia', 32.748, 77.548, 3.2), ('canopy', 'amberlight', 30, 205, None), ('end', 'amberlight', 250, 283, None)],
 'everest': [('build', 'ascension', 210.711, 254.7, 3.0), ('fall', 'ascension', 3.711, 48.711, 3.0), ('canopy', 'last-and-first-light', 158, 325, None), ('end', 'last-and-first-light', 420, 467, None)],
 'giza': [('build', 'uprising', 96.942, 141, 4.0), ('fall', 'uprising', 2.942, 62.942, 4.0), ('canopy', 'memories-of-stone', 60, 264, None), ('end', 'memories-of-stone', 286.5, 330, None)]}
T = np.array([np.roll([1, 0, 0, 0, .8, 0, 0, .9, 0, 0, 0, 0], k) for k in range(12)] + [np.roll([1, 0, 0, .8, 0, 0, 0, .9, 0, 0, 0, 0], k) for k in range(12)]); T /= np.linalg.norm(T, axis=1, keepdims=True); O = {}
for s in sys.argv[1:] or CUES:
    O[s] = {}
    for cue, trk, a, b, bar in CUES[s]:
        x = load(f'{SRC}/music/{trk}/{trk}.mp3', a, b - a); y = resample_poly(x, 1, 6); sr = 8000; f, t, Z = stft(y, sr, nperseg=4096, noverlap=4096 - 800, boundary=None); M = np.abs(Z)
        C = np.zeros((12, M.shape[1])); Bs = np.zeros((12, M.shape[1])); off = []
        for i in np.where((f > 60) & (f < 1800))[0]:
            p = 69 + 12 * np.log2(f[i] / 440); k = int(round(p)) % 12; w = np.exp(-((p - round(p)) / .25) ** 2); C[k] += w * M[i] ** .7; Bs[k] += w * M[i] * (f[i] < 230)
        # tuning: circular mean of the deviation of strong partials
        pk = np.where((M.mean(1) > np.percentile(M.mean(1), 97)) & (f > 200))[0]; dev = np.array([69 + 12 * np.log2(f[i] / 440) for i in pk]); tun = float(np.angle(np.sum(M.mean(1)[pk] * np.exp(2j * np.pi * dev))) / (2 * np.pi) * 100)
        if bar: E = np.arange(0, b - a - .5 * bar, bar).tolist() + [b - a]
        else:
            n = np.array([c / (np.linalg.norm(c) + 1e-9) for c in np.stack([np.convolve(q, np.ones(10) / 10, 'same') for q in C]).T]); d = np.r_[np.zeros(12), 1 - (n[24:] * n[:-24]).sum(1), np.zeros(12)]; E = [0.]
            for i in np.argsort(-d):
                q = float(t[i])
                if d[i] < .06: break
                if all(abs(q - e) > 3.2 for e in E) and q < b - a - 3: E.append(q)
            E = sorted(E) + [b - a]
        L = []
        for u, v in zip(E[:-1], E[1:]):
            w = (t >= u) & (t < v); c = C[:, w].mean(1); c /= np.linalg.norm(c) + 1e-9; bs = Bs[:, w].mean(1); bs /= bs.max() + 1e-9; sc = T @ c + .12 * np.r_[bs, bs]; k = int(sc.argmax()); L.append([round(u, 2), round(v, 2), k % 12, 'm' if k > 11 else 'M', round(float(sc[k]), 2), int(bs.argmax())])
        O[s][cue] = dict(tune=round(tun, 1), src=trk, a=a, b=b, bar=bar, chords=L); print(f"{s:8}{cue:7} tune {tun:+.0f}c  " + ' '.join(f"{'' if bar else str(int(l[0])) + ':'}{N[l[2]]}{'m' if l[3] == 'm' else ''}" for l in L), flush=True)
json.dump(O, open(f'{SRC}/harmony.json', 'w'))
