"""Our mixes against reference recordings, by numbers.   python tools/audio/compare.py out.json name=path[@from-to] …
LUFS, loudness range (EBU Tech 3342), 1/3-octave balance relative to the 100 Hz-10 kHz sum, stereo correlation and side/mid ratio, share of 2-5 kHz, crest"""
import json, sys
from dsp import *
from scipy.signal import welch
B = [31.5, 63, 125, 250, 500, 1000, 2000, 3150, 4000, 5000, 8000, 12500]
def lra(x):
    z = blocks(x, 3., .1); l = -0.691 + 10 * np.log10(z + 1e-12); a = l[l > -70]
    if len(a) < 10: return 0.
    r = a[a > -0.691 + 10 * np.log10(np.mean(10 ** ((a + .691) / 10))) - 20]; return float(np.percentile(r, 95) - np.percentile(r, 10))
def stat(x):
    m, s = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2; f, P = welch(m, SR, nperseg=8192); _, Ps = welch(s, SR, nperseg=8192); ref = P[(f > 100) & (f < 10000)].sum(); o = [10 * np.log10(P[(f > c / 1.26) & (f < c * 1.26)].sum() / ref + 1e-9) for c in B]
    wid = lambda a, b: 10 * np.log10(Ps[(f > a) & (f < b)].sum() / (P[(f > a) & (f < b)].sum() + 1e-15) + 1e-9)
    return dict(lufs=lufs(x), lra=lra(x), balance=[round(v, 1) for v in o], harsh=10 * np.log10(P[(f > 2000) & (f < 5000)].sum() / ref), width=[round(wid(*q), 1) for q in ((60, 250), (250, 2000), (2000, 10000))], corr=float(np.corrcoef(x[0], x[1])[0, 1]), crest=float(20 * np.log10(np.abs(x).max() / np.sqrt((x ** 2).mean()))))
R = {}
print(f"{'':16}{'LUFS':>6}{'LRA':>6}{'2-5k':>7}{'corr':>6}{'crest':>6}  side/mid lo mid hi     " + ' '.join(f'{b:>6}' for b in B))
for a in sys.argv[2:]:
    n, p = a.split('='); p, _, w = p.partition('@'); t0, t1 = map(float, w.split('-')) if w else (0, 0); x = load(p, t0, t1 - t0 if t1 else None, 2); q = R[n] = stat(x)
    print(f"{n:16}{q['lufs']:6.1f}{q['lra']:6.1f}{q['harsh']:7.1f}{q['corr']:6.2f}{q['crest']:6.1f}  {str(q['width']):22} " + ' '.join(f'{v:6.1f}' for v in q['balance']))
json.dump(R, open(sys.argv[1], 'w'))
