"""True clicks: a jump of one or two samples that stands alone. Percussion, breath and radio noise raise their whole neighbourhood, a click does not.
python tools/audio/clicks.py file.wav|ogg …  → time, height, ratio to the largest step within ±1 ms (a click is > 5 and > 0.004)"""
import sys, os
from dsp import *
from scipy.ndimage import maximum_filter1d
for f in sys.argv[1:]:
    x = load(f, ch=2); hits = []
    for c in x:
        d = np.abs(np.diff(c)); g = 3; w = 48
        m = maximum_filter1d(d, w); left = np.r_[np.full(g + w // 2, 1.), m[:-(g + w // 2)]]; right = np.r_[m[g + w // 2:], np.full(g + w // 2, 1.)]; r = d / (np.maximum(left, right) + 1e-6); i = np.where((r > 5) & (d > .004))[0]; hits += [(round(k / SR, 3), round(float(d[k]), 4), round(float(r[k]), 1)) for k in i]
    print(f'{os.path.basename(f):28} {len(hits)} clicks', sorted(hits)[:12])
