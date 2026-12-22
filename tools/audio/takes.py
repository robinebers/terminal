"""Diction: voices a line several ways, runs every take through the real voice chain and the bed it will be heard over, lets a speech
recogniser transcribe it, and keeps the best take that comes back word for word.
   python tools/audio/takes.py site:id[,id…] …        id 'count' = ready/set/go (three separate words)"""
import json, os, re, sys, itertools
sys.argv, JOBS = sys.argv[:1], sys.argv[1:]
from dsp import *; import fx, tts, soundfile as sf
from faster_whisper import WhisperModel
asr = WhisperModel('small.en', device='cpu', compute_type='int8', cpu_threads=3); L = json.load(open(f'{SRC}/trace/lines.json')); N = {'thirty': '30', 'dont': 'dont'}
words = lambda t: [N.get(w, w) for w in re.findall('[a-z0-9]+', re.sub("[’'-]", '', t.lower()))]
def bed(site, who, n):
    f = f'{site}_cab' if who != 'radio' else f'{site}_air'; x = load(f'{OUT}/fx/{f}.ogg', .3); x = np.resize(x, n); return norm(x, -24 if who != 'radio' else -34)
def score(x, text, site, who):
    p = int(.5 * SR); y = np.pad(x, (p, p)); y = y + bed(site, who, len(y)); a = resample_poly(y, 1, 3).astype(np.float32); a /= np.abs(a).max(); s, _ = asr.transcribe(a, beam_size=5, without_timestamps=True); s = list(s); got = ''.join(q.text for q in s); w, g = words(text), words(got); import difflib; r = difflib.SequenceMatcher(None, w, g).ratio(); return r, float(np.mean([q.avg_logprob for q in s])) if s else -9, got.strip()
for job in JOBS:
    site, ids = job.split(':'); C = tts.CAST[site]
    for i in ids.split(','):
        text = L[site][i]; role = 'radio' if i.startswith('radio') else 'pilot' if i in tts.PILOT else 'jm'; who = {'jm': 'loadmaster' if site == 'giza' else 'jumpmaster'}.get(role, role); v = C[role]; best = None
        base = re.sub(r'\.(\s|$)', r'!\1', text); alts = [base, text] + ([base.replace(',', '!'), text.replace(',', '...')] if ',' in text else [base + '!'])
        vs = [v] + ([(v[0], 'en-us', v[2])] if v[1] != 'en-us' else [])  # a rhotic reading keeps the r of 'flare' audible on a radio
        for vv, t, k in itertools.product(vs[::-1] if 'flare' in i else vs, dict.fromkeys(alts), (1.0, .88, .78, .7)):
            raw = tts.trim(tts.say(t, vv, vv[2] * k)); x = fx.voice_chain(resample_poly(raw, 2, 1).astype(float), who, i, site); goal = text
            if i == 'set': gap = np.zeros(int(.38 * SR)); side = [fx.voice_chain(load(f'{SRC}/voice_raw/{site}/{q}.wav'), who, q, site) for q in ('ready', 'go')]; x = np.concatenate([side[0], gap, x, gap, side[1]]); goal = 'Ready set go'  # too short to be judged on its own
            r, lp_, got = score(x, goal, site, who)
            if best is None or (r, lp_) > best[0]: best = ((r, lp_), raw, t, k, got)
            if r == 1 and lp_ > -.45: break
        d = f'{SRC}/voice_raw/{site}'; os.makedirs(d, exist_ok=True); sf.write(f'{d}/{i}.wav', best[1], 24000); open(f'{d}/{i}.txt', 'w').write(f'{text}|{v}|v1'); print(f'{site:8}{i:23}{best[0][0]:.2f} {best[0][1]:+.2f} x{best[3]}  {best[4][:80]}', flush=True)
