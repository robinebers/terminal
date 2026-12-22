"""Looks at rendered jumps.  python tools/audio/analyse.py palm_all [alps_all …] → table + docs/research/previews/audio_<name>.png"""
import json, sys
from dsp import *
from scipy.signal import stft
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/tmp/sky_audio/render'
def run(n):
    from scipy.io import wavfile
    j = json.load(open(f'{R}/{n}.json')); _, w = wavfile.read(f'{R}/{n}.wav'); x = w.T.astype(np.float64) / 32768; ev = {e[2]: e[0] for e in reversed(j['log'])}; z = -0.691 + 10 * np.log10(blocks(x, .4, .05) + 1e-12); T = np.arange(len(z)) * .05 + .2; ex = j['exitAt']
    lv = lambda a, b: -0.691 + 10 * np.log10(max(1e-12, np.mean(10 ** ((z[(T >= a) & (T < b)] + .691) / 10)))) if b > a else np.nan; g = lambda k, d=np.nan: ev.get(k, d)
    pu, ln, os_, op, td, dr = g('pull'), g('linestretch'), g('openingshock'), g('open'), g('touchdown'), g('door')
    S = [('build start', ex - 29, ex - 22), ('cabin closed', dr - 6, dr - .3), ('door open', dr + 2, ex - 3), ('last 1 s', ex - 1, ex), ('exit +1 s', ex, ex + 1), ('exit 1-5', ex + 1, ex + 5), ('5-9 s', ex + 5, ex + 9), ('terminal', ex + 18, pu - 3), ('snivel', ln + .3, os_ - .2), ('shock', os_ - .05, os_ + .5), ('silence', os_ + .7, os_ + 1.6), ('canopy 5-20', op + 5, op + 20), ('canopy late', td - 40, td - 8), ('touchdown', td, td + 1.5), ('ground', td + 4, td + 12)]
    print(f"== {n}: {lufs(x):.1f} LUFS, true peak {20*np.log10(tpeak(x[:, int(max(0,(ex-3))*SR):int((ex+20)*SR)])):.2f} dBTP (exit), sample peak {np.abs(x).max():.3f}, hit {1000*(j['hitAt']-ex):+.1f} ms, cpu {j['cpu']:.3f} ms"); print('  ' + ' | '.join(f'{a} {lv(b, c):.1f}' for a, b, c in S))
    # the audible hit: strongest low-band rise around the exit; clicks: isolated sample jumps against their neighbourhood
    y = x.mean(0); lo = lp(y, 140); e = np.sqrt(np.convolve(lo ** 2, np.ones(480) / 480, 'same')); h = int(ex * SR); q = e[h - 14400:h + 14400]; d = q[720:] - q[:-720]; print(f'  low-band impact at {(np.argmax(d) + 360 - 14400) / 48:+.0f} ms')
    dd = np.abs(np.diff(y, 2)); m = dd[:len(dd) // 480 * 480].reshape(-1, 480); pkk, med = m.max(1), np.median(m, 1); from scipy.ndimage import median_filter
    c = np.where((pkk > 14 * median_filter(med, 9) + .012))[0]; print('  click suspects (s from exit):', [round(i / 100 - ex, 2) for i in c[:14]], len(c))
    f, t, Z = stft(y, SR, nperseg=4096, noverlap=0, boundary=None); P = 20 * np.log10(np.abs(Z) + 1e-7); fig, ax = plt.subplots(2, 1, figsize=(19, 10), sharex=True, height_ratios=[2.2, 1]); ax[0].pcolormesh(t - ex, np.maximum(f, 25), P, vmin=-105, vmax=-28, cmap='magma', shading='nearest'); ax[0].set_yscale('log'); ax[0].set_ylim(30, 18000); ax[1].plot(T - ex, z, lw=.8); ax[1].set_ylim(-65, -5); ax[1].grid(alpha=.3)
    for t0, tt, k in j['log']:
        if k.startswith('phase') or k.startswith('light') or k == 'terminal': continue
        for a in ax: a.axvline(t0 - ex, color='c' if 'call' in k else 'w' if a is ax[0] else 'k', lw=.5, alpha=.7)
        ax[1].text(t0 - ex, -7, k.replace('call:', ''), rotation=90, fontsize=6, va='top')
    ax[0].set_title(n); ax[1].set_xlim(-30, T[-1] - ex); plt.tight_layout(pad=.5); plt.savefig(f'{ROOT}/docs/research/previews/audio_{n}.png', dpi=62); plt.close()
for n in sys.argv[1:]: run(n)
