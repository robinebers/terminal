"""Five worlds of sound: everything that belongs to one dive only.   python tools/audio/worlds.py palm|alps|canyon|everest|giza|common …
→ fx/<site>_*.ogg loops, fx/w_<site>.ogg one-shots (door, open, slider, collapse, step, slide, land, voices of the place), build_world_<site>.json"""
import json, sys
import score
from dsp import *
from fx import R, T, cuts, clicks, bell, seq, breath, tone
import fx
def thump(sec, f0, f1, d): return np.sin(2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-T(sec) / .05)) / SR) * np.exp(-T(sec) / d)
def lay(n, *xs):
    y = np.zeros((2, int(n * SR)))
    for g, at, x in xs: x = np.atleast_2d(x); x = np.repeat(x, 2, 0) if x.shape[0] == 1 else x; i = int(at * SR); m = min(x.shape[1], y.shape[1] - i); y[:, i:i + m] += g * x[:, :m]
    return y
def opening(k, f0, f1, dec, bright, snap, echo_t=(), echo_g=(), cut=3000, sec=1.6):
    """linen, webbing and air at once; the walls (or the lack of them) decide what comes back"""
    sn = cuts(hp(R('G39-19', 3.2, 16.6), 110), 4, 1.15, pre=.35, gap=1.5); a = warp(sn[k % 4][int(.30 * SR):], snap); b = warp(sn[(k + 1) % 4][int(.33 * SR):], snap * .9); y = lay(sec, (.9, 0, a), (.85, .03, pk(thump(.9, f0, f1, dec), 0)), (.5, .05, b), (.35, .17, cuts(hp(R('R24-18', 4, 18.6), 100), 3, .9, pre=.1, gap=1.4)[k % 3])); y = np.tanh(1.6 * lp(y, bright))
    return pk(score.echo(np.pad(y, ((0, 0), (0, int(2.2 * SR) if echo_t else 0))), echo_t, echo_g, cut) if echo_t else y, -1.5)
def warp(x, r): n = int(len(x) / r); return np.interp(np.arange(n) * r, np.arange(len(x)), x)
def slider(f0, f1, sec, lo, hi, seed):
    t = T(sec); z = np.sin(2 * np.pi * np.cumsum(f0 + (f1 - f0) * t / sec) / SR); y = np.tanh(3 * z) * bp(noise(sec, seed), lo, hi) * np.hanning(len(t)) ** .6; return pk(y, -5)
def falls(rate, cut, seed):
    """the canopy settling, three takes"""
    c = cuts(hp(R('R26-10', 5, 90), 100), 9, .8, pre=.12, gap=1.5); return [pk(lp(lay(2.4, (1, .0, warp(c[(seed + 3 * j) % 9], rate)), (.7, .35, warp(c[(seed + 3 * j + 1) % 9], rate * .85)), (.5, .9, warp(c[(seed + 3 * j + 2) % 9], rate * .75))), cut).mean(0), -4) for j in range(3)]
def loop_out(o, site, name, x, l=-23, kb=48, xf=2): y = loop(x, xf); y = limit(norm(y, l), -2); o['loops'][name] = encode(y, f'fx/{site}_{name}', kb, True); print(f'{site:8}{name:9}{y.shape[1]/SR:5.1f}s {lufs(y):6.1f}', flush=True)
def steps(x, n, sec, gap, lo=80, hi=8000): return cuts(lp(hp(x, lo), hi), n, sec, gap=gap)
def low(x, f): return lp(lp(x, f), f * 1.4)
def horn_far(ms, sec=6.5):  # the long horns of a monastery, from the roof across the valley
    y = sum(score.play('tuba', m, sec, 1., 2., .1 * np.sin(2 * np.pi * .23 * T(sec)) - np.exp(-T(sec) / .3)) for m in ms); return reverb(lp(y, 800), 5, 900, .6, .1)[:, :int((sec + 2.5) * SR)]
def spec(site):
    o = dict(loops={}); S = {}
    if site == 'palm':
        loop_out(o, site, 'cab', np.stack([peakeq(c, 190, 4, .8) for c in wide(even(hp(R('R02-44', 50, 88), 45)), 17.5)]), kb=64); loop_out(o, site, 'air', wide(even(lp(hp(R('G55-13', 13, 61), 60), 5200)), 21))
        loop_out(o, site, 'hum', wide(low(even(hp(R('G18-02', 6, 132), 45)), 520), 18), kb=40); sea = even(hp(R('DXBJumeiraBeach6am', 0, 62), 140), 4, .7); m = np.array(norm(wide(sea, 30), -25)); g = norm(wide(lp(hp(R('G21-01', 8, 54), 500), 5000), 22), -41); m[:, 4 * SR:26 * SR] += fade(g, 4, 4); loop_out(o, site, 'bed', m, kb=56, xf=3)
        loop_out(o, site, 'traffic', wide(even(lp(hp(R('G18-02', 6, 132), 60), 2600)), 18), xf=2.5); loop_out(o, site, 'boat', wide(even(hp(R('R05-45', 2.5, 25.5), 55)), 10), xf=1.2); jet = even(warp(hp(R('R05-44', 1, 12), 90), 1.35), .5); loop_out(o, site, 'jetski', np.stack([jet, np.roll(jet, 3 * SR)]), xf=1)
        c = score.H['palm']['fall']['chords']; club = lp(hp(score.palm('canopy', [[0, 1e9, 5, 'm', 1, 5]], 21.2), 40), 420); loop_out(o, site, 'club', club[:, int(9.6 * SR):int(21.2 * SR)], kb=40, xf=2.0)  # 9.6 s = four bars
        S['door'] = [pk(seq([(0, .9 * clicks([.02, .09], 700, .02, .3, 5)), (.12, pk(hp(R('R09-08', .2, 4.1), 80)[:int(1.9 * SR)], -3)), (1.95, .8 * clicks([.02], 260, .05, .4, 7))]), -3)]; S['rush'] = [pk(fade(lp(hp(R('G56-16', 5, 9), 120), 5000), .5, 2), -5)]
        S['open'] = [opening(0, 112, 45, .24, 7000, .92)]; S['slider'] = [slider(88, 42, 1.25, 400, 3800, 60)]; S['collapse'] = falls(.85, 4200, 0); S['step'] = steps(R('R10-45', 0, 18), 6, .42, .4, 90, 3800); S['slide'] = [pk(lp(c, 2600), -4) for c in cuts(hp(R('R09-55', .8, 17), 90), 2, 1.4, pre=.1, gap=3, b=.5)]
        S['gull'] = [reverb(c, 1.2, 3000, .2)[:, :int(2 * SR)] for c in cuts(hp(R('R04-46', 0, 12.8), 700), 5, .9, gap=1.4, b=.2)]; S['sig'] = None
    if site == 'alps':
        loop_out(o, site, 'cab', norm(wide(even(hp(R('G36-08', 9, 63), 60)), 17.5), -24) + norm(wide(even(hp(R('R02-44', 50, 88), 200)), 17.5), -27), kb=64); loop_out(o, site, 'ext', even(hp(R('G36-19', 4, 27), 55), .8), xf=1); loop_out(o, site, 'air', wide(even(hp(R('G56-26', 8, 60), 120)), 20))
        fall = even(hp(R('G53-24', 5, 90), 110)); loop_out(o, site, 'hum', wide(low(fall, 380), 16), kb=40); loop_out(o, site, 'waterfall', wide(fall, 16)); loop_out(o, site, 'bed', norm(wide(hp(R('SchynigePlatte', 2, 44), 260), 20), -27) + norm(wide(hp(R('20160810', 5, 60), 200), 20), -30), kb=64, xf=3)
        S['door'] = [pk(seq([(0, .7 * clicks([.02, .1], 900, .015, .3, 15)), (.1, pk(hp(R('R09-08', .2, 4.1), 80)[int(2.2 * SR):int(3.4 * SR)], -4)), (1.15, clicks([.01], 210, .06, .4, 17))]), -3)]; S['rush'] = [pk(fade(hp(R('G56-26', 9, 12.5), 250), .15, 1.8), -5)]
        S['open'] = [opening(1, 135, 52, .16, 12000, 1.12, (1.25, 2.3), (.30, .14), 1900)]; S['slider'] = [slider(118, 60, .95, 700, 6500, 61)]; S['collapse'] = falls(1.05, 6500, 1); S['step'] = [pk(c, -3) for c in steps(R('R11-05', .5, 12), 6, .4, .5, 90, 2900)]; S['slide'] = [pk(lp(c, 3400), -4) for c in cuts(hp(R('R10-45', 19, 47), 100), 2, 1.3, pre=.1, gap=3, b=.4)]
        S['church'] = [pk(fade(reverb(lp(hp(R('R30-18', 2.5, 37), 150)[:int(17.2 * SR)], 1500), 4, 1400, .8), .05, 4), -5)]; cb = hp(R('R25-19', 11, 44), 250); S['cow'] = [reverb(c, 1.4, 3500, .25)[:, :int(2 * SR)] for c in cuts(cb, 4, .9, gap=2, b=.3)]; S['moo'] = [reverb(lp(c, 2200), 2.2, 1500, .4)[:, :int(3.6 * SR)] for c in cuts(hp(R('G12-16', 2, 22), 120), 3, 2.1, pre=.25, gap=4, b=.6)]
        a = sum(score.play('horn', m, 1.5, .03, .2, 0, '_v3_') for m in (63, 66)); b = sum(score.play('horn', m, 1.9, .03, .5, 0, '_v3_') for m in (59, 62)); S['train'] = [pk(reverb(score.echo(np.stack([lp(np.r_[a, b, np.zeros(2 * SR)], 2400)] * 2), (1.4,), (.35,), 1300), 3.5, 1500, .5), -4)]
    if site == 'canyon':
        loop_out(o, site, 'cab', np.stack([peakeq(peakeq(c, 95, 4, 1.2), 1250, 3, 1.) for c in wide(even(hp(R('G05-15', 2, 124), 45)), 17)]) + norm(wide(even(hp(R('R02-20', 4.3, 14.5), 300), .7), 8)[:, np.arange(int(17 * SR)) % int(8 * SR)], -29), kb=64); loop_out(o, site, 'air', wide(even(hp(R('WIND_Gusty', .2, 21.8), 60), 1.2, .5), 10.4))
        riv = even(hp(R('WATRFlow_River_rapids', 1, 45), 70)); loop_out(o, site, 'hum', wide(low(riv, 420), 16), kb=40); loop_out(o, site, 'river', wide(riv, 16)); loop_out(o, site, 'bed', wide(hp(R('OVMAPCRICKETS', 88, 150), 180), 24), kb=56, xf=3); loop_out(o, site, 'gusts', wide(hp(R('G56-14', 6, 108), 130), 30), xf=3)
        rat = hp(R('G31-01', 3, 25), 120); S['door'] = [pk(seq([(0, clicks([.02], 500, .02, .3, 25)), (.08, pk(cuts(rat, 1, 1.5, pre=.1, gap=2)[0], -3)), (.5, .7 * pk(cuts(hp(R('R24-18', 4, 18.6), 100), 1, .95, pre=.2)[0], -3)), (1.6, .7 * clicks([.02, .06], 330, .04, .4, 27))]), -3)]; S['rush'] = [pk(fade(hp(R('WIND_Gusty', 14, 18), 90), .3, 1.8), -5)]
        S['open'] = [opening(2, 126, 40, .13, 9500, 1.05, (.62, 1.5, 2.1), (.24, .16, .08), 1500)]; S['slider'] = [slider(104, 50, 1.05, 900, 7500, 62)]; S['collapse'] = falls(.95, 7500, 2); S['step'] = [pk(c + .5 * np.pad(cuts(hp(R('R10-10', 3, 36), 1500), 6, .3, gap=.9)[i], (0, max(0, len(c) - int(.3 * SR))))[:len(c)], -3) for i, c in enumerate(steps(R('R11-11', .3, 10.3), 6, .4, .3, 80, 5200))]; S['slide'] = cuts(hp(R('R10-10', 3, 36), 90), 2, 1.5, pre=.1, gap=4, b=.5)
        S['raven'] = [np.asarray(reverb(score.echo(np.stack([np.pad(c, (0, int(1.8 * SR)))] * 2), (.7, 1.5), (.3, .15), 1800), 2.8, 2600, .4))[:, :int(3.4 * SR)] for c in cuts(hp(R('Hornbyrecycling', 0, 120), 500), 4, .8, gap=6)]
    if site == 'everest':
        ox = bp(noise(17.5, 71, 2), 1500, 5200); loop_out(o, site, 'cab', norm(wide(even(hp(R('G36-10', 8, 60), 70)), 17.5), -24) + norm(wide(even(hp(R('R02-44', 50, 88), 700)), 17.5), -31) + norm(ox, -38), kb=64); loop_out(o, site, 'ext', even(warp(hp(R('G36-13', 14, 36), 90), 1.07), .8), xf=1); loop_out(o, site, 'air', wide(even(hp(R('WIND_Cold_Arctic', 1, 80), 160), 1., .6), 20))
        loop_out(o, site, 'hum', wide(low(hp(R('WINDDsgn_Blizzard', 1, 44), 50), 300), 18), kb=40, xf=2.5); loop_out(o, site, 'bed', wide(hp(R('GurungNepal', 42, 108), 220), 30), kb=56, xf=3); loop_out(o, site, 'flags', wide(hp(R('Rokiskis', 4, 44), 180), 17)); loop_out(o, site, 'high', wide(hp(R('WINDDsgn_Blizzard', 1, 44), 60), 20), xf=2.5)
        S['door'] = [pk(seq([(0, .9 * clicks([.02, .05], 1250, .01, .3, 35)), (.14, pk(warp(hp(R('R09-08', .2, 4.1), 140)[int(1.0 * SR):int(2.4 * SR)], 1.2), -5)), (1.3, .8 * clicks([.01, .05], 520, .02, .4, 37))]), -3)]; S['rush'] = [pk(fade(hp(R('WIND_Cold_Arctic', 6, 10.5), 220), .2, 2.2), -5)]
        S['open'] = [opening(3, 165, 66, .10, 15000, 1.25, (1.9,), (.12,), 1200)]; S['slider'] = [slider(150, 84, .8, 1100, 9000, 63)]; S['collapse'] = falls(1.2, 9000, 0); S['step'] = [pk(c, -3) for c in steps(R('R11-03', .2, 11), 6, .4, .4, 100, 9000)]; S['slide'] = cuts(hp(R('R10-17', .5, 14), 130), 2, 1.3, pre=.1, gap=3, b=.4)
        yb = resample_poly(hp(R('R25-19', 11, 44), 250), 3, 2); S['yak'] = [reverb(c, 1.8, 2800, .35)[:, :int(2.4 * SR)] for c in cuts(yb, 4, 1.4, gap=2.4, b=.4)]; S['horns'] = [horn_far((25, 37)), horn_far((30, 37))]; S['dog'] = [reverb(lp(c, 3000), 2.2, 1700, .45)[:, :int(3 * SR)] for c in cuts(hp(R('ANMLDog_Distant', 4, 90), 250), 3, 1.6, pre=.1, gap=9, b=.4)]; S['bowls'] = [pk(reverb(score.bowl(m, 6, m), 4, 2600, .4)[:, :int(7 * SR)], -6) for m in (61, 56)]
    if site == 'giza':
        prop = even(hp(R('G07-13', 4, 66), 38)); jet = even(hp(R('R02-44', 50, 88), 60)); hold = norm(wide(prop, 17.5), -23) + norm(wide(jet, 17.5), -26); loop_out(o, site, 'cab', np.stack([peakeq(peakeq(peakeq(c, 68, 5, 1.6), 136, 4, 1.8), 410, 2.5, 1.2) for c in hold]), kb=72); loop_out(o, site, 'ext', even(hp(load(f'{SRC}/ref/c130_jato.flac', .4, 7.6), 50), 1, .6), kb=64, xf=.9)
        sand = hp(R('sandstorm', 8, 120), 60); loop_out(o, site, 'air', wide(even(sand, 1.5, .7), 24)); far = hp(R('cairotraffic', 4, 124), 120); loop_out(o, site, 'hum', wide(low(even(far), 600), 24), kb=40, xf=3); loop_out(o, site, 'city', wide(lp(far, 3800), 32), xf=4); loop_out(o, site, 'bed', wide(hp(R('sandstorm', 60, 250), 90), 30), xf=4); loop_out(o, site, 'hooves', wide(hp(R('R13-11', 2, 42), 110), 15), l=-25, xf=2); loop_out(o, site, 'vendors', wide(lp(hp(R('G16-22', 2, 26.5), 200), 4500), 10), xf=1.5)
        S['door'] = [fx.ramp()]; S['ramp'] = fx.plates(); S['rush'] = [pk(fade(low(hp(R('sandstorm', 100, 105), 50), 1800), 1, 2.5), -5)]
        S['open'] = [opening(2, 92, 33, .36, 5200, .78, sec=1.9)]; S['slider'] = [slider(70, 33, 1.6, 300, 3000, 64)]; S['collapse'] = falls(.72, 3300, 2); S['step'] = steps(R('R10-35', 40, 62), 6, .48, .45, 60, 2000); S['slide'] = [pk(lp(c, 1900), -4) for c in cuts(hp(R('R19-20', .3, 7.4), 60), 2, 1.8, pre=.1, gap=2.5, b=.7)]
        cam = hp(R('G12-05', 4, 23), 160); cam2 = hp(R('1400Sebcat', 10, 36), 250); S['camel'] = [reverb(fade(cam[int(a * SR):int((a + d) * SR)], .15, .5), 1., 2500, .12)[:, :int((d + .6) * SR)] for a, d in ((1.5, 1.9), (4.6, 1.6), (10.2, 2.1))] + [reverb(c, 1., 2500, .12)[:, :int(2 * SR)] for c in cuts(cam2, 2, 1.3, gap=4, b=.4)]
        S['horse'] = [reverb(fade(x, .02, .3), 1., 3000, .12)[:, :int(2.2 * SR)] for x in (hp(R('G38-15', 10.7, 12.4), 250), hp(R('R12-55', 1.75, 3.0), 250), hp(R('G38-16', 1.95, 2.7), 120), hp(R('G38-16', 6.1, 6.9), 120))]
    S.pop('sig', None); gap = np.zeros((1, int(.12 * SR))); M = {}; P = [gap]; pos = gap.shape[1]
    for n, xs in S.items():
        for x in xs: y = np.atleast_2d(x); y = y if y.shape[0] == 1 else y.mean(0, keepdims=True) * 1.25; y = y * (.75 / max(np.abs(y).max(), 1e-9)) * (1 if n != 'rush' else .9); M.setdefault(n, []).append([round(pos / SR, 5), round(y.shape[1] / SR, 4)]); P += [y, gap]; pos += y.shape[1] + gap.shape[1]
    A = np.concatenate(P, 1); o['shots'] = encode(A, f'fx/w_{site}', 72); o['shots']['s'] = M; json.dump(o, open(f'{SRC}/build_world_{site}.json', 'w'), indent=1); print(f'{site}: {len(M)} kinds {sum(map(len, M.values()))} takes {A.shape[1]/SR:.0f}s', flush=True)
def signature(site):
    """what the menu says when a dive is chosen: two seconds of its own lead instrument"""
    D = score.Desk(3.4); p, r = D.put, None
    if site == 'palm': [p(score.oud(m, 1.6, i, -.6 if i == 0 else 0), t, .8, -.2) for i, (t, m) in enumerate([(0, 53), (.3, 60), (.45, 65), (.75, 63)])]; p(score.hit1('darbuka', 'Darbuka_1_hit_vl1', 0), 0, .7); y = reverb(D.out(), 1.4, 4200, .2)
    if site == 'alps': [p(lp(score.play('horn', m, d, .05, .4, -1. * np.exp(-T(d) / .045), '_v2_'), 2100), t, .9, -.2) for t, m, d in ((0, 52, .6), (.5, 59, .6), (1.0, 64, 1.7))]; y = reverb(score.echo(D.out(), (1.1,), (.35,), 1500), 3.2, 2600, .3)
    if site == 'canyon': p(score.slide([49, 53, 58, 56], [.18, .3, .6, 1.6], 3, 2), 0, .9, -.1); p(score.hit1('tom', 'TomL_HitM_v3', 0, -5), .0, .7); y = reverb(D.out(), 2.4, 2100, .2)
    if site == 'everest': p(score.bowl(49, 3.4, 1), 0, .9); p(score.bowl(56, 3, 2), .5, .5, .4); p(score.hit1('handbell', '', 0, 0), .05, .12); y = reverb(D.out(), 5, 3000, .4)[:, :5 * SR]
    if site == 'giza': [p(score.hit1('frame', 'HDrumL_Hit_v', k, -4), t, g) for k, (t, g) in enumerate([(0, 1), (.5, .5), (.75, .7)])]; n = int(2.3 * SR); c = np.interp(np.arange(n) / SR, [0, .5, .6, 1.1, 1.2, 2.3], [57, 57, 58, 58, 57, 57]); x = score.play('sax', 57, 2.3, .15, .7, score.gaussian_filter1d(c, .05 * SR) - 57); p(peakeq(lp(x, 1500, 1), 620, 6, 1.2), .3, .8, -.1); y = reverb(D.out(), 3, 2600, .3)
    return pk(fade(y[:, :int(4.4 * SR)], .002, 1.2), -7)
if __name__ == '__main__':
    for a in sys.argv[1:]: spec(a)
