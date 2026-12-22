"""Shared offline DSP: decode, filters, BS.1770 loudness, true peak, seamless loops, Opus encoding."""
import os, subprocess
import numpy as np, imageio_ffmpeg
from scipy.signal import butter, sosfilt, sosfiltfilt, resample_poly, lfilter, fftconvolve
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')); SRC = f'{ROOT}/assets_src/audio'; OUT = f'{ROOT}/public/assets/audio'; SR = 48000
FF = imageio_ffmpeg.get_ffmpeg_exe()
db = lambda x: 10 ** (x / 20)
def load(p, ss=0, t=None, ch=1):
    a = [FF, '-v', 'error', '-threads', '1', '-ss', str(ss)] + (['-t', str(t)] if t else []) + ['-i', p, '-ac', str(ch), '-ar', str(SR), '-f', 'f32le', '-']
    x = np.frombuffer(subprocess.run(a, capture_output=True, check=True).stdout, np.float32).astype(np.float64)
    return x.reshape(-1, ch).T if ch > 1 else x
def hp(x, f, n=2): return sosfilt(butter(n, f, 'high', fs=SR, output='sos'), x)
def lp(x, f, n=2): return sosfilt(butter(n, min(f, SR * .49), 'low', fs=SR, output='sos'), x)
def bp(x, a, b, n=2): return sosfilt(butter(n, [a, b], 'band', fs=SR, output='sos'), x)
def peakeq(x, f, g, q=1.0):
    A = 10 ** (g / 40); w = 2 * np.pi * f / SR; al = np.sin(w) / (2 * q); a0 = 1 + al / A
    return lfilter(np.array([1 + al * A, -2 * np.cos(w), 1 - al * A]) / a0, np.array([1, -2 * np.cos(w) / a0, (1 - al / A) / a0]), x)
def shelf(x, f, g, high=True):
    A = 10 ** (g / 40); w = 2 * np.pi * f / SR; c = np.cos(w); al = np.sin(w) / 2 * np.sqrt(2); s = 2 * np.sqrt(A) * al; k = 1 if high else -1
    b = [A * ((A + 1) + k * (A - 1) * c + s), -2 * k * A * ((A - 1) + k * (A + 1) * c), A * ((A + 1) + k * (A - 1) * c - s)]
    a = [(A + 1) - k * (A - 1) * c + s, 2 * k * ((A - 1) - k * (A + 1) * c), (A + 1) - k * (A - 1) * c - s]
    return lfilter(np.array(b) / a[0], np.array(a) / a[0], x)
def kw(x):
    y = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585], x)
    return lfilter([1, -2, 1], [1, -1.99004745483398, 0.99007225036621], y)
def blocks(x, win=.4, hop=.1):
    x = np.atleast_2d(x); y = kw(x); c = np.cumsum(np.pad((y ** 2).sum(0), (1, 0))); n = int(win * SR); h = int(hop * SR); i = np.arange(0, max(1, len(c) - n), h)
    return (c[np.minimum(i + n, len(c) - 1)] - c[i]) / n
def lufs(x):
    z = blocks(x); l = -0.691 + 10 * np.log10(z + 1e-12); g = z[l > -70]
    if not len(g): return -99.
    g = g[-0.691 + 10 * np.log10(g) > -0.691 + 10 * np.log10(g.mean()) - 10]; return float(-0.691 + 10 * np.log10(g.mean()))
def tpeak(x):
    x = np.atleast_2d(x); return max(float(np.abs(resample_poly(c, 4, 1)).max()) for c in x)
def limit(x, ceil=-1.2, look=.004, rel=.12):
    """stereo-linked look-ahead limiter on the 4x-oversampled envelope"""
    from scipy.ndimage import minimum_filter1d
    x = np.atleast_2d(x); c = db(ceil); L = x.shape[1]; B = 8; m = -(-L // B)  # gain computer runs on 8-sample blocks
    pk = np.max([np.pad(np.abs(resample_poly(k, 4, 1))[:L * 4], (0, (m * B - L) * 4)).reshape(m, -1).max(1) for k in x], 0)
    n = max(1, int(look * SR / B)); g = minimum_filter1d(np.minimum(1, c / np.maximum(pk, 1e-9)), 2 * n + 1); gdb = -20 * np.log10(g); a = np.exp(-B / (rel * SR)); y = np.zeros(m); s = 0.
    if gdb.max() > 0:
        for i, v in enumerate(gdb.tolist()): s = v if v > s else s * a + v * (1 - a); y[i] = s
    k = np.hanning(n + 2)[1:-1]; y = np.convolve(np.pad(y, n, 'edge'), k / k.sum(), 'same')[n:-n]; return x * db(-np.interp(np.arange(L), np.arange(m) * B + B / 2, y))
def norm(x, l): return x * db(l - lufs(x))
def pk(x, p=-3): return x * db(p) / max(1e-9, np.abs(x).max())
def fade(x, a=.005, b=.02):
    x = np.array(x, float); n = int(a * SR); m = int(b * SR); L = x.shape[-1]; n = min(n, L); m = min(m, L)
    if n: x[..., :n] *= np.sin(np.linspace(0, np.pi / 2, n)) ** 2
    if m: x[..., L - m:] *= np.cos(np.linspace(0, np.pi / 2, m)) ** 2
    return x
def loop(x, xf=1.5):
    """last xf seconds are cross-faded (equal power) into the head: the end runs into the start without a seam"""
    n = int(xf * SR); w = np.linspace(0, np.pi / 2, n); y = np.array(x[..., :x.shape[-1] - n]); y[..., :n] = x[..., :n] * np.sin(w) + x[..., x.shape[-1] - n:] * np.cos(w); return y
def wide(x, sec):
    """decorrelated stereo from a mono recording: two different stretches of the same take"""
    n = int(sec * SR); d = min(len(x) - n, len(x) // 2); return np.stack([x[:n], x[d:d + n]])
def even(x, win=1.5, amt=.8):
    """flatten slow level drift so that a loop does not breathe"""
    e = np.sqrt(sosfiltfilt(butter(1, 1 / win, 'low', fs=SR, output='sos'), np.atleast_2d(x).mean(0) ** 2).clip(1e-10)); return x * (np.median(e) / e) ** amt
def noise(sec, seed, ch=1):
    r = np.random.default_rng(seed).standard_normal((ch, int(sec * SR))); return r[0] if ch == 1 else r
def reverb(x, rt=2.5, bright=3500, wet=.3, pre=.02, seed=5):
    n = int(rt * 1.2 * SR); r = np.random.default_rng(seed).standard_normal((2, n)); t = np.arange(n) / SR; r = lp(r * 10 ** (-3 * t / rt), bright); r /= np.sqrt((r ** 2).sum(1, keepdims=True))
    x = np.atleast_2d(x); x = np.repeat(x, 2, 0) if x.shape[0] == 1 else x; p = int(pre * SR); w = np.stack([fftconvolve(x[i], r[i]) for i in (0, 1)]); y = np.zeros((2, x.shape[1] + n + p)); y[:, :x.shape[1]] += x; y[:, p:p + w.shape[1]] += w * wet; return y
PAD = .25
def encode(x, name, kbps, loopable=False, app='audio'):
    """→ OUT/<name>.ogg. Loops get PAD seconds of wrapped audio on both sides so the codec never sees the seam; play [PAD, PAD+len)."""
    x = np.atleast_2d(x); L = x.shape[1]; p = int(PAD * SR)
    if loopable: x = np.concatenate([x[:, -p:], x, x[:, :p]], 1)
    os.makedirs(os.path.dirname(f'{OUT}/{name}.ogg'), exist_ok=True); f = f'{OUT}/{name}.ogg'
    subprocess.run([FF, '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', str(x.shape[0]), '-i', '-', '-c:a', 'libopus', '-b:a', f'{kbps}k', '-vbr', 'on', '-application', app, '-map_metadata', '-1', f], input=x.T.astype(np.float32).tobytes(), check=True)
    return dict(f=f'{name}.ogg', d=round(L / SR, 5), **(dict(a=PAD, b=round(PAD + L / SR, 5)) if loopable else {}))
