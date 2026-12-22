"""Raw neural speech (Kokoro-82M, Apache-2.0) for every CallId of a site.
   python tools/audio/tts.py site [site …]     reads assets_src/audio/trace/lines.json (from trace.mjs)
   → assets_src/audio/voice_raw/<site>/<id>.wav + .txt  (24 kHz mono, resumable: a line is redone only when text, voice or speed change)"""
import json, os, re, sys, time
import numpy as np, onnxruntime as ort, soundfile as sf
from kokoro_onnx import Kokoro
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
M = os.environ.get('KOKORO_DIR', '/tmp/sky_audio/tts_model')
# (voice, language for the phonemes, speed). A voice reading another language's phonemes keeps its accent.
CAST = {
    'palm':    dict(jm=('am_fenrir', 'en-us', 1.12), pilot=('bm_lewis', 'en-gb', 1.12), radio=('af_heart', 'en-us', 1.03)),
    'alps':    dict(jm=('bm_george', 'en-gb', 1.10), pilot=('bm_fable', 'en-gb', 1.15), radio=('bf_isabella', 'en-gb', 1.0)),
    'canyon':  dict(jm=('am_michael', 'en-us', 1.12), pilot=('am_onyx', 'en-us', 1.12), radio=('am_adam', 'en-us', 1.04)),
    'everest': dict(jm=('bm_daniel', 'en-gb', 1.08), pilot=('am_puck', 'en-us', 1.12), radio=('hm_psi', 'en-us', 0.94)),
    'giza':    dict(jm=('am_onyx', 'en-us', 1.12), pilot=('am_eric', 'en-us', 1.12), radio=('af_sarah', 'en-us', 1.0)),
}
PILOT = {'two_minutes', 'thirty_seconds'}
SAY = {'Lauterbrunnen': 'lˈaʊtɚbɹˌʊnən', 'Syangboche': 'sjˈɑːŋboʊtʃˌeɪ'}
so = ort.SessionOptions(); so.intra_op_num_threads = 2; so.inter_op_num_threads = 1
kok = Kokoro.from_session(ort.InferenceSession(f'{M}/kokoro.onnx', so, providers=['CPUExecutionProvider']), f'{M}/voices.bin')
def phon(text, lang):
    p = kok.tokenizer.phonemize(text.replace('’', "'"), lang)
    for w, r in SAY.items():
        if w in text: p = p.replace(kok.tokenizer.phonemize(w, lang).strip(), r)
    return p
def say(text, v, speed=None):
    a, sr = kok.create(phon(text, v[1]), voice=v[0], speed=speed or v[2], lang=v[1], is_phonemes=True, trim=False)
    assert sr == 24000; return np.asarray(a, np.float32)
def trim(a, pad=0.02, th=0.012):
    e = np.convolve(np.abs(a), np.ones(240) / 240, 'same'); i = np.where(e > th * max(1e-3, np.abs(a).max()) + 1e-3)[0]
    return a[max(0, i[0] - int(pad * 24000)): i[-1] + int(0.07 * 24000)]
def split3(a):
    """'Ready! Set! Go!' said in one breath, cut at its two widest pauses: keeps the rhythm and the rise of a real count."""
    a = trim(a); e = np.convolve(np.abs(a), np.ones(360) / 360, 'same'); q = e < 0.03 * e.max(); runs = []; s = None
    for i, b in enumerate(q):
        if b and s is None: s = i
        if not b and s is not None: runs.append((i - s, s, i)); s = None
    runs = sorted((r for r in sorted(runs, reverse=True)[:2]), key=lambda r: r[1])
    if len(runs) < 2 or min(r[0] for r in runs) < 700: return None
    c = [0, (runs[0][1] + runs[0][2]) // 2, (runs[1][1] + runs[1][2]) // 2, len(a)]
    P = [trim(a[c[i]:c[i + 1]]) for i in range(3)]
    return P if all(0.28 < len(p) / 24000 < 0.95 for p in P) else None
if __name__ == '__main__':
    L = json.load(open(f'{ROOT}/assets_src/audio/trace/lines.json'))
    for site in sys.argv[1:]:
        d = f'{ROOT}/assets_src/audio/voice_raw/{site}'; os.makedirs(d, exist_ok=True); C = CAST[site]
        def fresh(i, key):
            t = f'{d}/{i}.txt'; return os.path.exists(f'{d}/{i}.wav') and os.path.exists(t) and open(t).read() == key
        def put(i, a, key): sf.write(f'{d}/{i}.wav', a, 24000); open(f'{d}/{i}.txt', 'w').write(key); print(site, i, f'{len(a)/24000:.2f}s', flush=True)
        ck = f'count|{C["jm"]}|v2'
        if not all(fresh(i, ck) for i in ('ready', 'set', 'go')):
            parts = None
            for txt, sp in (('Ready! ... Set! ... Go!', 0.95), ('Ready... Set... Go!', 0.88), ('Ready! Set! Go!', 0.8)):
                parts = split3(say(txt, C['jm'], sp))
                if parts: break
            if not parts: print(site, 'count: no clean pauses, separate takes'); parts = [trim(say(w, C['jm'], 0.95)) for w in ('Ready!', 'Set!', 'Go!')]
            for i, a in zip(('ready', 'set', 'go'), parts): put(i, a, ck)
        for i, text in L[site].items():
            if i in ('ready', 'set', 'go'): continue
            v = C['radio' if i.startswith('radio') else 'pilot' if i in PILOT else 'jm']; key = f'{text}|{v}|v1'
            if fresh(i, key): continue
            spoken = re.sub(r'\.(\s|$)', r'!\1', text) if v is C['jm'] else text
            put(i, trim(say(spoken, v)), key)
