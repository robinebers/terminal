"""One clock, five places: cuts the film from clips and sound passes made by tools/film.mjs.
   trailer.py sound            sound passes (effects + voices per site, music of one site)
   trailer.py clips [names]    films the shots (skips finished ones; delete a clip to redo it)
   trailer.py cut out.mp4      assembles picture and sound
Every shot is [name, site, from, to, options]; times are mission-clock seconds of that site's jump, 'td' = its touchdown, 'pull' = its pull."""
import json, os, subprocess, sys, tempfile
import numpy as np
from scipy.io import wavfile
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); D = os.path.join(ROOT, 'shots/film'); FPS = int(os.environ.get('FPS', 60)); SIZE = os.environ.get('SIZE', '1920x1080'); SR = 48000
MUSIC = 'alps'; SECS = 340
import imageio_ffmpeg; FF = imageio_ffmpeg.get_ffmpeg_exe()
SHOTS = [
    # one countdown, handed from place to place on the storyboard's own cuts
    ['01', 'palm', -29.98, -27.2, dict(caption='PALM JUMEIRAH|DUBAI|13,000 FT   08:10')],
    ['02', 'giza', -27.2, -24.4, dict(caption='GIZA|EGYPT|13,300 FT   16:45')],
    ['03', 'canyon', -24.4, -20.8, dict(caption='GRAND CANYON|ARIZONA|16,100 FT   17:52')],
    ['04', 'everest', -20.8, -17.3, dict(caption='EVEREST|NEPAL|23,000 FT   07:45')],
    ['05', 'giza', -17.3, -14.2, {}],
    ['06', 'alps', -14.2, -11.0, dict(caption='LAUTERBRUNNEN|SWISS ALPS|15,100 FT   12:10')],
    ['07', 'canyon', -11.0, -7.7, {}],
    ['08', 'everest', -7.7, -3.5, {}],
    ['09', 'giza', -3.5, 3.38, {}],  # the run and the dive: the music hits here
    # freefall
    ['10', 'giza', 4.6, 10.4, dict(hud='off')],  # they come about, and there are the pyramids
    ['11', 'everest', 19.2, 23.8, dict(hud='off', view='flyer')],
    ['12', 'palm', 31.6, 36.6, dict(hud='full')],
    ['13', 'canyon', 23.5, 33.0, dict(hud='off')],
    # opening, canopies
    ['14', 'alps', 'pull-1.2', 'pull+3.4', dict(hud='off')],
    ['15', 'alps', 'pull+3.4', 'pull+8.6', dict(hud='off', view='helmet')],
    ['16', 'giza', 'td-89.5', 'td-82.5', dict(hud='off')],  # under canopy: moments in which they turn
    ['17', 'palm', 'td-81.5', 'td-75', dict(hud='full')],
    ['18', 'alps', 'td-40.5', 'td-34', dict(hud='off')],
    ['19', 'everest', 'td-30', 'td-24', dict(hud='off')],
    ['20', 'giza', 'td-6', 'td+9.6', dict(hud='off')],
]
# music follows its own jump, so its hit, hush, bloom and ending stay intact: (first shot, start in the music site's mission time)
CUES = [('01', -29.98), ('14', 'pull-1.2'), ('20', 'td-6')]

meta = {}
def info(site):
    if site not in meta: meta[site] = json.load(open(f'{D}/{site}_fx.json'))
    return meta[site]
def when(site, x):
    if not isinstance(x, str): return x
    k, off = ('td', x[2:]) if x.startswith('td') else ('pull', x[4:]); return info(site)['phases'][{'td': 'landed', 'pull': 'deploy'}[k]] + float(off or 0)
def frame_at(site, t): return int(np.searchsorted(np.array(info(site)['t']), t))

def sound():
    for s in ('palm', 'alps', 'canyon', 'everest', 'giza'):
        if not os.path.exists(f'{D}/{s}_fx.json'): subprocess.run(['node', f'{ROOT}/tools/film.mjs', 'sound', s, str(SECS), f'shots/film/{s}_fx.wav', '--fps', str(FPS), '--stem', 'nomusic'], check=True, cwd=ROOT)
    if not os.path.exists(f'{D}/music.json'): subprocess.run(['node', f'{ROOT}/tools/film.mjs', 'sound', MUSIC, str(SECS), 'shots/film/music.wav', '--fps', str(FPS), '--stem', 'music'], check=True, cwd=ROOT)

def clips(only):
    for n, s, a, b, o in SHOTS:
        if only and n not in only: continue
        out = f'{D}/{n}_{s}.mp4'
        if os.path.exists(out.replace('.mp4', '.json')): continue
        cmd = ['node', f'{ROOT}/tools/film.mjs', 'clip', s, f'{when(s, a):.4f}', f'{when(s, b):.4f}', out, '--fps', str(FPS), '--size', SIZE, '--view', o.get('view', 'chase'), '--hud', o.get('hud', 'full')]
        if 'caption' in o: cmd += ['--caption', o['caption']]
        subprocess.run(cmd, check=True, cwd=ROOT)

def cut(out):
    L = [json.load(open(f'{D}/{n}_{s}.json')) | dict(name=n) for n, s, *_ in SHOTS]; total = sum(c['frames'] for c in L); N = int(total / FPS * SR) + SR * 4; mix = np.zeros((N, 2)); spf = SR / FPS
    load = lambda p: wavfile.read(p)[1].astype(np.float64) / 32768
    fx = {s: load(f'{D}/{s}_fx.wav') for s in {c['site'] for c in L}}; mus = load(f'{D}/music.wav'); at = 0; starts = {}; F = int(0.05 * SR)
    for c in L:  # effects and voices are cut with the picture, with short overlapping fades
        starts[c['name']] = at; a = int(c['firstFrame'] * spf); n = int(c['frames'] * spf); x = fx[c['site']][max(0, a - F):a + n + F].copy(); r = np.sin(np.linspace(0, np.pi / 2, 2 * F))[:, None]; x[:2 * F] *= r; x[-2 * F:] *= r[::-1]; p = max(0, at - F); mix[p:p + len(x)] += x[:N - p]; at += n
    end = at; X = int(0.6 * SR)
    for k, (n, t) in enumerate(CUES):
        a = int(frame_at(MUSIC, when(MUSIC, t)) * spf); p = starts[n]; stop = starts[CUES[k + 1][0]] + X if k + 1 < len(CUES) else end + SR * 4; x = mus[a:a + stop - p].copy(); r = np.sin(np.linspace(0, np.pi / 2, X))[:, None]
        if k: x[:X] *= r
        x[-X:] *= r[::-1]; mix[p:p + len(x)] += x[:N - p]
    tail = int(3.4 * SR); mix[end + int(0.4 * SR):end + int(0.4 * SR) + tail] *= np.linspace(1, 0, tail)[:, None] ** 1.5; mix[end + int(0.4 * SR) + tail:] = 0
    pk = np.abs(mix).max(); mix *= min(1.0, 0.86 / pk); wavfile.write(f'{D}/mix.wav', SR, (mix * 32767).astype(np.int16)); print(f'{total} frames, {total / FPS:.1f} s, mix peak before gain {pk:.2f}')
    lst = f'{D}/list.txt'; open(lst, 'w').write(''.join(f"file '{D}/{c['name']}_{c['site']}.mp4'\n" for c in L)); dur = total / FPS
    end_card = f'{D}/end.png'; card(end_card); card_s = 5.5
    vf = f"[0:v]fps={FPS},format=yuv420p,fade=t=out:st={dur - 0.7:.3f}:d=0.7[a];[1:v]fps={FPS},format=yuv420p,fade=t=in:st=0:d=0.8,fade=t=out:st={card_s - 0.8}:d=0.8[b];[a][b]concat=n=2:v=1:a=0[v]"
    subprocess.run([FF, '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-loop', '1', '-framerate', str(FPS), '-t', str(card_s), '-i', end_card, '-i', f'{D}/mix.wav', '-filter_complex', vf, '-map', '[v]', '-map', '2:a', '-c:v', 'libx264', '-crf', os.environ.get('CRF', '20'), '-preset', os.environ.get('PRESET', 'medium'), '-af', 'volume=3.5dB,alimiter=limit=0.88:attack=5:release=150:level=0', '-c:a', 'aac', '-b:a', '256k', '-movflags', '+faststart', '-shortest', out], check=True); print(out, f'{os.path.getsize(out) / 1e6:.0f} MB')

def card(path):
    from PIL import Image, ImageDraw, ImageFont
    from fontTools.ttLib import TTFont
    W, H = map(int, SIZE.split('x')); ttf = os.path.join(tempfile.gettempdir(), 'terminal_jost.ttf')
    if not os.path.exists(ttf):
        f = TTFont([os.path.join(ROOT, 'public/assets/ui/fonts', x) for x in os.listdir(os.path.join(ROOT, 'public/assets/ui/fonts')) if 'jost' in x.lower()][0]); f.flavor = None; f.save(ttf)
    im = Image.new('RGB', (W, H), (5, 7, 10)); d = ImageDraw.Draw(im)
    def text(s, size, y, sp, col):
        f = ImageFont.truetype(ttf, int(size * H)); w = sum(d.textlength(c, font=f) for c in s) + sp * H * (len(s) - 1); x = (W - w) / 2
        for c in s: d.text((x, y * H), c, font=f, fill=col); x += d.textlength(c, font=f) + sp * H
    text('TERMINAL', 0.085, 0.425, 0.030, (246, 243, 236)); text('Five jumps under the real sun, in your browser', 0.024, 0.555, 0.0, (170, 172, 176))
    for k, s in enumerate(('Music: “Wayfarer” by Scott Buckley (www.scottbuckley.com.au), CC BY 4.0, edited', 'Map data © OpenStreetMap contributors · © swisstopo · USGS · USDA · contains modified Copernicus Sentinel data', 'All credits for sounds, models and data: skydive-opus.vercel.app')): text(s, 0.0165, 0.80 + 0.034 * k, 0.0, (138, 141, 146))
    im.save(path)

if __name__ == '__main__':
    os.makedirs(D, exist_ok=True); m = sys.argv[1]
    sound() if m == 'sound' else clips(sys.argv[2:]) if m == 'clips' else cut(sys.argv[2])
