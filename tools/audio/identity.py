"""Do the five dives sound different?  python tools/audio/identity.py [render-dir]
Per dive and phase: tempo, key, centroid, crest, onsets/s, strongest modulation. Then distances between dives, against the distance of a dive
to itself 5 s later. Reads <dir>/<site>_all.wav + .json.  → assets_src/audio/identity.json, docs/research/previews/audio_identity.png"""
import json, sys
from dsp import *
from scipy.signal import stft
from scipy.io import wavfile
SITES = ['palm', 'alps', 'canyon', 'everest', 'giza']; N = 'C C# D D# E F F# G G# A A# B'.split(); W = sys.argv[1] if len(sys.argv) > 1 else '/tmp/sky_audio/render'
KM = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]); Km = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]); mel = 2595 * np.log10(1 + np.geomspace(40, 11000, 27) / 700)
E = np.geomspace(40, 11000, 25); MB = [.25, .5, 1, 2, 4, 8, 16]
def feat(x):
    m = x.mean(0); f, t, Z = stft(m, SR, nperseg=4096, noverlap=4096 - 480, boundary=None); P = np.abs(Z) ** 2; b = np.array([10 * np.log10(P[(f >= a) & (f < c)].sum(0) + 1e-9) for a, c in zip(E[:-1], E[1:])]); lev = 10 * np.log10(P.sum(0) + 1e-9); bal = b.mean(1) - b.mean(); var = b.std(1)
    on = np.maximum(0, np.diff(np.log1p(300 * np.sqrt(P)), axis=1)).mean(0); th = np.convolve(on, np.ones(60) / 60, 'same'); pk = (on[1:-1] > on[:-2]) & (on[1:-1] >= on[2:]) & (on[1:-1] > 1.5 * th[1:-1] + .002); rate = pk.sum() / (len(m) / SR)
    e = np.sqrt((P / P.sum(1, keepdims=True).clip(1e-12)).sum(0)); e = e - e.mean(); M = np.abs(np.fft.rfft(e * np.hanning(len(e)))) ** 2; fm = np.fft.rfftfreq(len(e), 480 / SR); mod = np.array([M[(fm >= a) & (fm < 2 * a)].sum() for a in MB]); mod = 10 * np.log10(mod / mod.sum() + 1e-4)
    c = np.zeros(12)
    for i in np.where((f > 80) & (f < 1800))[0]: c[int(round(69 + 12 * np.log2(f[i] / 440))) % 12] += np.sqrt(P[i].mean())
    key = max([(np.corrcoef(np.roll(KM, k), c)[0, 1], N[k]) for k in range(12)] + [(np.corrcoef(np.roll(Km, k), c)[0, 1], N[k] + 'm') for k in range(12)])[1]
    o = on - th; ac = np.correlate(o, o, 'full')[len(o) - 1:]; lag = np.arange(len(ac)) * 480 / SR; q = (lag > .4) & (lag < 1.3); j = int(np.argmax(ac * q)); strength = ac[j] / ac[0]
    return dict(tempo=round(60 / lag[j], 1) if strength > .08 else 0, pulse=round(float(strength), 2), key=key, centroid=round(float((P.mean(1) * f).sum() / P.mean(1).sum())), crest=round(float(20 * np.log10(np.abs(x).max() / np.sqrt((x ** 2).mean()))), 1), onsets=round(float(rate), 1), mod=MB[int(np.argmax(mod))], lufs=round(lufs(x), 1)), np.r_[bal, var, 4 * np.log(rate + .2), mod * .5, 14 * (c / np.linalg.norm(c))]
def phases(j):
    ev = {k: t for t, _, k in reversed(j['log'])}; ex = j['exitAt']; op, td = ev['open'], ev['touchdown']; return dict(build=(ex - 24, ex - 7), exit=(ex, ex + 9), freefall=(ex + 14, min(ev['pull'] - 1, ex + 34)), canopy=(op + 30, op + 75), landing=(td - 4, td + 11))
F, V, Vs = {}, {}, {}
for s in SITES:
    x = wavfile.read(f'{W}/{s}_all.wav')[1].T / 32768; ph = phases(json.load(open(f'{W}/{s}_all.json')))
    for p, (a, b) in ph.items():
        c = lambda u, v: x[:, int(max(0, u) * SR):int(v * SR)]; d = 1.5 if p in ('exit', 'landing') else 5; F[s, p], V[s, p] = feat(c(a, b)); Vs[s, p] = feat(c(a + d, b + d) if p != 'freefall' else c(a - 2, b - 2))[1]
P = list(ph); print(f"{'':9}{'phase':9} tempo pulse key   centroid crest onsets/s  mod Hz   LUFS")
for p in P:
    for s in SITES: q = F[s, p]; print(f"{s:9}{p:9} {q['tempo'] or '-':>5} {q['pulse']:5} {q['key']:4} {q['centroid']:7} Hz {q['crest']:5} {q['onsets']:7} {q['mod']:8} {q['lufs']:8}")
tot = np.zeros((5, 5)); ok = True
for p in P:
    sc = np.stack([V[s, p] for s in SITES]).std(0) * .5 + 1.5; D = np.array([[np.sqrt((((V[a, p] - (Vs if a == b else V)[b, p]) / sc) ** 2).mean()) for b in SITES] for a in SITES]); tot += D / len(P); off = D[~np.eye(5, dtype=bool)].min(); self_ = np.diag(D).max(); ok &= off > self_
    print(f'{p:9} nearest pair {off:.2f}  farthest from itself {self_:.2f}  ' + ('distinct' if off > self_ else 'TOO CLOSE: ' + ', '.join(f'{SITES[i]}-{SITES[j]}' for i in range(5) for j in range(i) if D[i, j] <= self_)))
print('mean over phases (diagonal = a dive against itself, shifted)\n' + ' ' * 9 + ''.join(f'{s:>9}' for s in SITES)); [print(f'{s:9}' + ''.join(f'{v:9.2f}' for v in r)) for s, r in zip(SITES, tot)]; print('ALL DISTINCT' if ok else 'NOT DISTINCT IN EVERY PHASE')
json.dump(dict(features={f'{s}/{p}': v for (s, p), v in F.items()}, matrix=tot.round(3).tolist(), distinct=bool(ok)), open(f'{SRC}/identity.json', 'w'), indent=1)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 6, figsize=(22, 4))
for a, p in zip(ax, P):
    for s in SITES: a.semilogx(np.sqrt(E[:-1] * E[1:]), V[s, p][:24], label=s, lw=1.4)
    a.set_title(p); a.grid(alpha=.3); a.set_ylim(-35, 30)
ax[0].legend(fontsize=8); ax[0].set_ylabel('band level, dB'); im = ax[5].imshow(tot, cmap='viridis'); ax[5].set_xticks(range(5), SITES, fontsize=8); ax[5].set_yticks(range(5), SITES, fontsize=8); [ax[5].text(j, i, f'{tot[i, j]:.2f}', ha='center', va='center', color='w') for i in range(5) for j in range(5)]; ax[5].set_title('distance'); plt.tight_layout(); plt.savefig(f'{ROOT}/docs/research/previews/audio_identity.png', dpi=60)
