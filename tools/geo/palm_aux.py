"""Aux rasters for palm: water distance, paved weight, canopy, baked imagery shadow."""
from palm_common import *
from palm_water import load_part, to_world
from palm_height import water_polys, sea_mask, smooth, POND
import pickle, shapely, sys, time, functools
from scipy.ndimage import distance_transform_edt as edt
RES = 2048
WIDTH = dict(motorway=15, trunk=13, primary=11, secondary=9.5, tertiary=8, residential=6.5, unclassified=6.5, living_street=5.5, service=4.5, motorway_link=7, trunk_link=7, primary_link=6.5,
             secondary_link=6, tertiary_link=6, footway=2.2, pedestrian=5, cycleway=2.5, path=1.5, track=3, steps=2, raceway=10, construction=8)


def road_w(t):
    k = t.get('highway'); w = WIDTH.get(k)
    if w is None: return 0
    try: n = float(t.get('lanes', 0))
    except ValueError: n = 0
    try: ww = float(t.get('width', '0').replace('m', ''))
    except ValueError: ww = 0
    return ww or (n * 3.5 + 1 if n else w)


@functools.lru_cache(None)
def layers():
    """Vector layers in world metres, cached."""
    p = CACHE + '/aux_layers.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    A, L, Pt = load_part('areas_near'), load_part('lines'), load_part('points')
    g = shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in A]))); T = [a[1] for a in A]
    paved, green, lawn, wood = [], [], [], []
    for q, t in zip(g, T):
        lu, le, na, go = t.get('landuse'), t.get('leisure'), t.get('natural'), t.get('golf')
        if t.get('amenity') in ('parking', 'fuel') or t.get('aeroway') in ('apron', 'taxiway', 'runway', 'helipad', 'hangar', 'terminal') or t.get('area:aeroway') or t.get('area:highway') or t.get('man_made') in ('pier', 'bridge', 'quay') \
           or (t.get('highway') and t.get('area') == 'yes') or t.get('place') == 'square' or le in ('track',) or (le == 'pitch' and t.get('surface') not in ('grass', 'sand') and t.get('sport') in ('tennis', 'basketball', 'padel')): paved.append(q)
        if lu == 'grass' or go in ('fairway', 'green', 'tee', 'driving_range') or (le == 'pitch' and t.get('surface') in ('grass', 'artificial_turf', None) and t.get('sport') in ('soccer', 'football', 'cricket', None)): lawn.append(q)
        elif na in ('wood', 'scrub', 'tree_group') or lu in ('forest', 'orchard') or go == 'rough' or lu == 'flowerbed': wood.append(q)
        elif le in ('park', 'garden', 'golf_course'): green.append(q)
    rl, rw = [], []
    for w, t, _, near in L:
        if near and t.get('highway') and t.get('tunnel') != 'yes' and road_w(t): rl.append(w); rw.append((road_w(t), t['highway']))
    rl = list(to_world(shapely.from_wkb(rl)))
    tr = [(p[0], p[1]) for p in Pt if p[2].get('natural') == 'tree']; tx, tz = F.from_lonlat(*np.array(tr).T)
    rows = to_world(shapely.from_wkb([l[0] for l in L if l[1].get('natural') == 'tree_row' and l[3]])) if any(l[1].get('natural') == 'tree_row' for l in L) else []
    r = dict(paved=paved, green=green, lawn=lawn, wood=wood, roads=(rl, rw), trees=np.column_stack([tx, tz]), rows=list(rows)); pickle.dump(r, open(p, 'wb'), -1)
    print({k: len(v) for k, v in r.items()}); return r


def lines(img, ls, ws, half, val=255):
    res = img.shape[0]; s = res / (2 * half); B = shapely.box(-half * 1.02, -half * 1.02, half * 1.02, half * 1.02); a = np.asarray(ls, object)
    for i in np.flatnonzero(shapely.intersects(a, B)):
        w = ws[i] * s; c = np.round(((np.asarray(a[i].coords)[:, :2] + half) * s - .5) * 16).astype(np.int32)
        cv2.polylines(img, [c], False, val if w >= 1 else int(val * max(w, .15)), max(1, int(round(w))), cv2.LINE_8, 4)


@functools.lru_cache(None)
def bld():
    return pickle.load(open(CACHE + '/bld_h.pkl', 'rb'))


def buildings_h(half, res):
    """Roof height raster (m)."""
    g, h, X, Z = bld(); o = np.argsort(h); k = o[(np.abs(X[o]) < half + 300) & (np.abs(Z[o]) < half + 300)]
    return fill_polys(g[k], half, res, out=np.zeros((res, res), np.float32), values=[float(v) for v in h[k]])


@functools.lru_cache(None)
def far_built():
    A = [a for a in load_part('areas_far') if a[1].get('landuse') in ('residential', 'commercial', 'industrial', 'retail', 'port')]; L = [l for l in load_part('lines') if not l[3] and l[1].get('highway') in ('motorway', 'trunk', 'primary')]
    return shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in A]))), list(to_world(shapely.from_wkb([l[0] for l in L]))), [2.2 * road_w(l[1]) for l in L]


wp = functools.lru_cache(None)(water_polys)


def far_built_roads(): _, r, w = far_built(); return [(q, v / 2.2) for q, v in zip(r, w)]


def aux(k):
    t0 = time.time(); Ls = layers(); half = P.half_of(k); t = 2 * half / RES; big, td, lakes, pond = wp(); pad = 20; n = RES + 2 * pad; H = half + pad * t
    # R water: 2x supersampled signed distance
    w = fill_polys([big] + td + lakes + ([pond] if k < 7 else []), H, 2 * n).astype(bool)
    if k >= 9:
        ex = np.load(f'{CACHE}/extra_{k}.npy').astype(np.uint8); ex = cv2.resize(np.pad(ex, pad, mode='edge'), (2 * n, 2 * n), interpolation=cv2.INTER_LINEAR); w &= ex == 0
    d = np.where(w, edt(w) - .5, -(edt(~w) - .5)).astype(np.float32) / 2; d = cv2.resize(d, (n, n), interpolation=cv2.INTER_AREA)[pad:-pad, pad:-pad]; wet = cv2.resize(w.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)[pad:-pad, pad:-pad]
    r = np.clip(np.rint(128 + d / 16 * 127), 0, 255).astype(np.uint8); del w
    # G paved / built, 2x supersampled
    pv = fill_polys(Ls['paved'], half, 2 * RES, 255); lines(pv, *(Ls['roads'][0], [x[0] for x in Ls['roads'][1]]), half); g, h, X, Z = bld(); fill_polys(g, half, 2 * RES, 255, out=pv)
    G = cv2.resize(pv, (RES, RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; del pv
    if k >= 7:       # beyond the detailed OSM window: town land use and trunk roads
        fg, fr, frw = far_built(); f2 = fill_polys(fg, half, RES, 255).astype(np.float32) / 255; rr = np.zeros((RES, RES), np.uint8); lines(rr, fr, frw, half); G = np.maximum(G, np.maximum(f2 * .45, rr / 255.))
    if k == 0: G[fill_polys([pond.buffer(1.4).difference(pond)], half, RES) > 0] = 1
    # vegetation index
    if k <= 7:
        x, z = F.grid(k, 1024 if k else 512); N, Rr = near_band('nir', x, z), near_band('red', x, z); v = (N - Rr) / (N + Rr + .02); v = cv2.resize(v, (RES, RES), interpolation=cv2.INTER_CUBIC)
        # tower shadows and dark asphalt fake an index: need some near-infrared
        v = smooth(.16, .46, v) * smooth(.08, .16, cv2.resize(N, (RES, RES)))
    else:
        m = np.load(f'{CACHE}/far{k}_rgbn.npy', mmap_mode='r'); N, Rr = [cv2.resize(np.array(m[..., j], np.float32) * 1e-4, (RES, RES), interpolation=cv2.INTER_AREA) for j in (3, 0)]; v = smooth(.16, .5, (N - Rr) / (N + Rr + .02))
    lawn, wood, green = [cv2.resize(fill_polys(Ls[q], half, RES if k > 2 else RES, 255), (RES, RES)).astype(np.float32) / 255 for q in ('lawn', 'wood', 'green')]
    tree = np.full((RES, RES), .62, np.float32); tree = np.where(green > 0, .5, tree); tree = np.where(lawn > 0, .04, tree); tree = np.where(wood > 0, .95, tree)
    B = np.maximum(v * tree, wood * .25 * (v > .1)) * (1 - G * (.9 if t < 9 else .5))
    if k <= 6:
        td_ = np.zeros((RES, RES), np.uint8); tr = Ls['trees']; tr = tr[(np.abs(tr) < half + 5).all(1)]; s = 1 / t
        for x, z in tr: cv2.circle(td_, (int(((x + half) * s - .5) * 16), int(((z + half) * s - .5) * 16)), max(4, int(2.6 * s * 16)), 235 if t < 4 else 90, -1, cv2.LINE_AA, 4)
        lines(td_, Ls['rows'], [4.5] * len(Ls['rows']), half, 220); B = np.maximum(B, td_ / 255.)
    B *= 1 - np.clip(wet * 1.2, 0, 1)
    if k == 0: B = cv2.GaussianBlur(B.astype(np.float32), (0, 0), 1.2)
    G *= 1 - np.clip(wet, 0, 1) * (0 if k < 3 else 1) * (G < .99)
    if k >= 6:                                                  # housing 0.6-1, roads, car parks and aprons at most 0.35, open land 0
        import far_built as FB; fr = far_built_roads(); G = FB.final('palm', k, wet, Ls['paved'], list(zip(Ls['roads'][0], [q[0] for q in Ls['roads'][1]])) + fr)
    A = np.zeros((RES, RES), np.uint8)        # the painted colour carries no cast shadows
    u8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    e = P.write_aux(SITE, k, r, u8(G), u8(B), A); print(k, e, 'water', round(float((r > 128).mean()), 3), 'paved', round(float(G.mean()), 3), 'canopy', round(float(B.mean()), 3), 'shadow', round(float(A.mean() / 255), 3), round(time.time() - t0, 1), 's', flush=True)
    return e


if __name__ == '__main__':
    for k in (map(int, sys.argv[1:]) if len(sys.argv) > 1 else range(11)): aux(k)
