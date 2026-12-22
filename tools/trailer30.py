"""Thirty seconds, five jumps: every cut on the beat of "Uprising" (120 bpm, one beat = 0.5 s).
   trailer30.py sound | clips [names] | cut out.mp4        working folder: shots/film/t30
Shots: name, site, start (mission seconds; 'pull' / 'td' + offset), beats on screen, view, words. The music's hit falls on beat 8 (the first exit) and again on beat 37 (the lines come tight)."""
import json, os, subprocess, sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); D = f'{ROOT}/shots/film/t30'; FF = imageio_ffmpeg.get_ffmpeg_exe(); FPS, SR, B, BAR = 60, 48000, .5, 138; W, H = 1920, 1080
SHOTS = [
    ('a1', 'palm', -28.4, 3, 'chase', ''), ('a2', 'giza', -16.6, 2, 'chase', ''), ('a3', 'everest', -2.0, 1, 'chase', ''), ('a4', 'canyon', -1.6, 1, 'chase', ''), ('a5', 'giza', -.80, 1, 'chase', ''),
    ('j1', 'palm', -.12, 3, 'chase', 'PALM JUMEIRAH'), ('j2', 'alps', -.12, 3, 'chase', 'SWISS ALPS'), ('j3', 'canyon', -.12, 3, 'chase', 'GRAND CANYON'), ('j4', 'everest', -.12, 3, 'chase', 'EVEREST'), ('j5', 'giza', -.12, 4, 'chase', 'GIZA'),
    ('f1', 'everest', 20.4, 3, 'flyer', ''), ('f2', 'canyon', 28.7, 4, 'chase', ''), ('f3', 'palm', 32.6, 3, 'chase', ''),
    ('o1', 'alps', 'pull-.15', 5, 'chase', ''), ('o2', 'alps', 'pull+3.5', 2, 'helmet', ''),
    ('c1', 'giza', 'td-86', 3, 'chase', ''), ('c2', 'palm', 'td-81', 3, 'chase', ''), ('c3', 'alps', 'td-35.6', 3, 'chase', ''),
    ('l1', 'palm', 'td-.5', 2, 'chase', ''), ('l2', 'giza', 'td+4.3', 3, 'chase', ''),
]
CARD = 5; HITS = (8, 37)
def info(s): return json.load(open(f'{D}/{s}_fx.json'))
def when(s, x):
    if not isinstance(x, str): return x
    k = 'td' if x.startswith('td') else 'pull'; return info(s)['phases'][{'td': 'landed', 'pull': 'deploy'}[k]] + float(x[len(k):] or 0)
def ogg(n): return np.frombuffer(subprocess.run([FF, '-v', 'error', '-i', f'{ROOT}/public/assets/audio/music/{n}.ogg', '-f', 'f32le', '-ac', '2', '-ar', str(SR), '-'], capture_output=True, check=True).stdout, np.float32).reshape(-1, 2).astype(np.float64)
def sound():
    for s in ('palm', 'alps', 'canyon', 'everest', 'giza'):
        if not os.path.exists(f'{D}/{s}_fx.json'): subprocess.run(['node', f'{ROOT}/tools/film.mjs', 'sound', s, '345', f'{D}/{s}_fx.wav', '--fps', str(FPS), '--stem', 'effects'], check=True, cwd=ROOT)
def clips(only):
    for n, s, a, b, v, _ in SHOTS:
        if (only and n not in only) or os.path.exists(f'{D}/{n}.json'): continue
        t = when(s, a); subprocess.run(['node', f'{ROOT}/tools/film.mjs', 'clip', s, f'{t:.4f}', f'{t + b * B + .06:.4f}', f'{D}/{n}.mp4', '--fps', str(FPS), '--size', f'{W}x{H}', '--view', v, '--hud', 'off', '--clean', '1'], check=True, cwd=ROOT)
def font(size, w):
    p = f'{D}/jost.ttf'
    if not os.path.exists(p):
        from fontTools.ttLib import TTFont
        f = TTFont(f'{ROOT}/public/assets/ui/fonts/jost-var.woff2'); f.flavor = None; f.save(p)
    f = ImageFont.truetype(p, size); f.set_variation_by_axes([w]); return f
def words(im, s, size, y, sp, col, w):
    d = ImageDraw.Draw(im); f = font(size, w); L = sum(d.textlength(c, font=f) for c in s) + sp * (len(s) - 1); x = (W - L) / 2
    for c in s: d.text((x, y), c, font=f, fill=col); x += d.textlength(c, font=f) + sp
def cut(out):
    total = (sum(x[3] for x in SHOTS) + CARD) * B; N = int(total * SR); fx = np.zeros((N, 2)); at = 0.; F = int(.03 * SR); starts = {}
    for n, s, _, b, *_ in SHOTS:  # wind and aircraft, cut with the picture
        x = wavfile.read(f'{D}/{s}_fx.wav')[1].astype(np.float64) / 32768; a = int(json.load(open(f'{D}/{n}.json'))['firstFrame'] / FPS * SR); L = int(b * B * SR); q = x[a - F:a + L + F].copy(); r = np.sin(np.linspace(0, np.pi / 2, 2 * F))[:, None]; q[:2 * F] *= r; q[-2 * F:] *= r[::-1]
        p = max(0, int(at * SR) - F); q = q[:N - p]; fx[p:p + len(q)] += q; starts[n] = at; at += b * B
    M = ogg('giza_build'); hit = 30.5; mus = np.zeros((N, 2)); h0, h1 = (h * B for h in HITS)
    a = M[int((hit - h0) * SR):]; L = min(len(a), int((h1 - .06) * SR)); a = a[:L].copy(); k = int(.9 * SR); e = int(1.1 * SR); lead = np.linspace(.7, 1, int(h0 * SR)); a[:len(lead)] *= lead[:, None] * 1.05; a[-e:] *= np.linspace(1, 0, e)[:, None] ** 1.3; mus[:L] += a
    b = M[int(hit * SR):][:N - int(h1 * SR)].copy(); e = int(2.2 * SR); b[-e:] *= np.linspace(1, 0, e)[:, None] ** 1.2; mus[int(h1 * SR):int(h1 * SR) + len(b)] += b
    boom = sosfilt(butter(4, 130, 'low', fs=SR, output='sos'), M[int(hit * SR):int((hit + 1.1) * SR)], axis=0) * np.linspace(1, 0, int(1.1 * SR))[:, None] ** 2  # each exit gets its own blow
    for n in ('j2', 'j3', 'j4', 'j5', 'c1'): p = int(starts[n] * SR); mus[p:p + len(boom)] += .85 * boom
    end = int((total - CARD * B) * SR); g = np.ones(N); g[end:] = np.maximum(0, 1 - np.arange(N - end) / (.5 * SR)); i0 = int(h0 * SR); g[:i0] *= .62; br = int(.14 * SR); d = np.linspace(1, .22, br); g[i0 - br:i0] *= d; mus[i0 - br:i0] *= d[:, None]  # quieter before the first exit, and a breath right before it
    mix = mus * .95 + fx * g[:, None] * .75; mix *= .9 / np.abs(mix).max(); wavfile.write(f'{D}/mix.wav', SR, (mix * 32767).astype(np.int16))
    enc = subprocess.Popen([FF, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-i', f'{D}/mix.wav', '-vf', 'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-c:v', 'libx264', '-crf', '17', '-preset', 'medium', '-af', 'volume=1.5dB,alimiter=limit=0.88:attack=3:release=120:level=0', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', out], stdin=subprocess.PIPE); frames = 0
    for n, s, _, b, _, t in SHOTS:
        need = int(b * B * FPS); p = subprocess.Popen([FF, '-v', 'error', '-i', f'{D}/{n}.mp4', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE); over = None
        if t: im = Image.new('L', (W, H), 0); words(im, t, 104, 782, 15, 255, 600); over = np.asarray(im).astype(np.float32)[770:930, :, None] / 255
        for i in range(need):
            f = np.frombuffer(p.stdout.read(W * H * 3), np.uint8).reshape(H, W, 3).copy()
            if over is not None: al = over * min(1, (i + 1) / 3) * min(1, max(0, (need - i) / 10)); z = f[770:930].astype(np.float32); f[770:930] = z * (1 - al) + 250 * al
            if n in ('j1', 'o1') and (i < 5 if n == 'j1' else 90 <= i < 95): z = .5 * (1 - (i % 90) / 5); f = (f * (1 - z) + 255 * z).astype(np.uint8)  # a flash on the two hits
            f[:BAR] = 0; f[-BAR:] = 0; enc.stdin.write(f.tobytes()); frames += 1
        p.stdout.close(); p.kill()
    im = Image.new('RGB', (W, H), (5, 7, 10)); words(im, 'TERMINAL', 150, 385, 42, (250, 247, 240), 500); words(im, 'Five real skydives. In your browser.', 40, 590, .5, (205, 206, 208), 400); words(im, 'skydive-opus.vercel.app', 40, 655, .5, (240, 122, 60), 500)
    words(im, 'Music: “Uprising” by Scott Buckley (www.scottbuckley.com.au), CC BY 4.0, edited', 19, 915, 0, (150, 153, 158), 400); words(im, 'Map data © OpenStreetMap contributors · © swisstopo · USGS · USDA · contains modified Copernicus Sentinel data', 19, 948, 0, (150, 153, 158), 400); c = np.asarray(im).astype(np.float32)
    m = int(CARD * B * FPS)
    for i in range(m): enc.stdin.write((c * min(1, (i + 1) / 8) * min(1, (m - i) / 14)).astype(np.uint8).tobytes()); frames += 1
    enc.stdin.close(); assert enc.wait() == 0; print(out, frames, 'frames', frames / FPS, 's', round(os.path.getsize(out) / 1e6, 1), 'MB')
if __name__ == '__main__': sound() if sys.argv[1] == 'sound' else clips(sys.argv[2:]) if sys.argv[1] == 'clips' else cut(sys.argv[2])
