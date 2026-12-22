"""Measures the ENCODED score: position of the exit hit, loudness contour, true peak, loop seams.  → docs/research/previews/audio_score.png"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from dsp import *
def job(s):
    M = json.load(open(f'{SRC}/build_music_{s}.json')); R = []
    for k, m in M.items():
        x = load(f'{OUT}/{m["f"]}', ch=2); q = dict(site=s, cue=k, dec=x.shape[1] / SR, want=m['d'], lufs=lufs(x), tp=20 * np.log10(tpeak(x)))
        z = -0.691 + 10 * np.log10(blocks(x, .4, .1) + 1e-12); q['curve'] = z[::2]
        if 'hit' in m:
            h = int(m['hit'] * SR); y = x.mean(0); lo = lp(y, 160); e = np.sqrt(np.convolve(lo ** 2, np.ones(480) / 480, 'same')); w = slice(h - 24000, h + 24000); d = e[w][480:] - e[w][:-480]; q['hit_ms'] = (np.argmax(d) + 240 - 24000) / 48
            q['step'] = lufs(x[:, h:h + SR]) - lufs(x[:, h - SR:h]); mom = -0.691 + 10 * np.log10(blocks(x, .4, .01) + 1e-12); q['loudest_at'] = np.argmax(mom) * .01 + .2 - m['hit']
        if 'a' in m:
            a, b = int(m['a'] * SR), int(m['b'] * SR); j = np.concatenate([x[:, b - 4800:b], x[:, a:a + 4800]], 1); dd = np.abs(np.diff(hp(j.mean(0), 3000)))[4000:]; q['seam_x'] = dd[790:812].max() / (np.percentile(dd, 99.5) + 1e-9); q['seam_db'] = lufs(x[:, a:a + SR]) - lufs(x[:, b - SR:b])
        R.append(q)
    return R
if __name__ == '__main__':
    with ProcessPoolExecutor(3) as ex: R = [q for r in ex.map(job, ['palm', 'alps', 'canyon', 'everest', 'giza', 'title']) for q in r]
    for q in R: print(f"{q['site']:8}{q['cue']:7} dec {q['dec']:.3f}/{q['want']:.3f}  {q['lufs']:6.1f} LUFS {q['tp']:5.1f} dBTP " + (f" hit {q['hit_ms']:+.1f} ms  step {q['step']:.1f} dB  loudest at {q['loudest_at']:+.2f}s" if 'hit_ms' in q else '') + (f" seam {q['seam_x']:.2f}x  level {q['seam_db']:+.1f} dB" if 'seam_x' in q else ''))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(6, 4, figsize=(18, 16)); [a.axis('off') for a in ax.flat]
    for i, s in enumerate(['palm', 'alps', 'canyon', 'everest', 'giza', 'title']):
        for j, q in enumerate([q for q in R if q['site'] == s]):
            a = ax[i, j]; a.axis('on'); a.plot(np.arange(len(q['curve'])) * .2, q['curve'], lw=.9); a.set_ylim(-50, -5); a.set_title(f"{s} {q['cue']}", fontsize=9); a.grid(alpha=.3)
            if q['cue'] == 'build': a.axvline(30.5, color='r', lw=.7)
    plt.tight_layout(); plt.savefig(f'{ROOT}/docs/research/previews/audio_score.png', dpi=55)
