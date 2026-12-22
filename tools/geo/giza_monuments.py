"""monuments.json: everything ancient on the plateau for the landmark builder. World x (east), z (south), metres; altitudes in the pack's datum."""
from giza_common import *
from giza_osm import load_part, to_world
from giza_base import pyramids, ruins
E_ = json.load(open(CACHE + '/height_entries.json')); HL = [P.read_height(SITE, E_[k]) for k in range(6)]
r2 = lambda q: [[round(float(a), 2), round(float(b), 2)] for a, b in q]


def alt(x, z, lo=2):
    k = max(lo, next(k for k in range(6) if max(abs(x), abs(z)) < P.half_of(k) * .97)); h = P.half_of(k); return float(HL[k][int((z + h) / (2 * h) * RES), int((x + h) / (2 * h) * RES)])


def ground(poly): """median and range of the pack's terrain around an outline"""; p = np.asarray(poly.buffer(2).exterior.segmentize(4).coords); v = [alt(*q) for q in p]; return round(float(np.median(v)), 2), [round(min(v), 1), round(max(v), 1)]


def rect(g):
    """minimum rectangle as NW NE SE SW corners, size E-W, N-S, azimuth of the N-S sides"""
    q = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]; c = q.mean(0); a = np.degrees(np.arctan2(q[:, 0] - c[0], -(q[:, 1] - c[1]))) % 360; o = [int(np.argmin(np.abs((a - t + 180) % 360 - 180))) for t in (315, 45, 135, 225)]
    if len(set(o)) < 4: o = list(np.argsort(a))[3:] + list(np.argsort(a))[:3]
    q = q[o]; w, h = (math.dist(q[0], q[1]) + math.dist(q[3], q[2])) / 2, (math.dist(q[0], q[3]) + math.dist(q[1], q[2])) / 2; d = (q[0] + q[1] - q[2] - q[3]) / 2; return q, w, h, math.degrees(math.atan2(d[0], -d[1]))


def square(c, s, az): a = math.radians(az); ex, ez = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]); return np.array([np.array(c) + ex * u * s / 2 + ez * v * s / 2 for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def main():
    R = ruins(); py = pyramids(); near = lambda x, z, d=25: min((g for g, t in R if math.hypot(g.centroid.x - x, g.centroid.y - z) < d), key=lambda g: math.hypot(g.centroid.x - x, g.centroid.y - z)); M = {}
    meta = dict(khufu=dict(name='Great Pyramid of Khufu (G I)', height_original=146.6, height_now=138.7, slope_deg=51.84, courses_now=203, state='stepped core courses, casing gone; flat broken top about 10 m wide with a survey mast', platform_width=0.41, src=['Dash 2015 (side 230.363 m, mean azimuth -3.6 arcmin)', 'Petrie 1883']),
        khafre=dict(name='Pyramid of Khafre (G II)', height_original=143.87, height_now=136.4, slope_deg=53.17, state='casing survives at the top; below it regular small steps, then rough irregular core', casing_cap=dict(from_m=104, to_m=136.4, note='top quarter of the pyramid (Lehner, The Complete Pyramids); ragged lower edge, +-6 m'), regular_steps_from_m=75, granite_base_course_height_m=1.05, escarpment=dict(height_m=9, side='west and north', note='rock-cut step around the levelled court; present in the pack terrain'), src=['Petrie 1883 (sides 8471.9 8475.2 8476.9 8475.5 in, azimuth -5.43 arcmin, angle 53 deg 10)', 'Nell & Ruggles 2014', 'Lehner 1997']),
        menkaure=dict(name='Pyramid of Menkaure (G III)', height_original=65.55, height_now=61.0, slope_deg=51.17, state='core with granite casing left on the lower courses (16 courses, to 16.4 m above base originally); vertical gash in the north face', granite_to_m=16.4, breach=dict(face='north', width_m=[2.5, 5.7], from_m=15.4, to_m=37.8, offset_from_axis_m=0, note='22.4 m high between steps 15 and 44 (Indonesia Journal of Social Studies 7(2), 2024, 238-244); step levels from Petrie; an inner tier carries the axis mark (Lehner)'), src=['Petrie 1883 (E 4149.2, S 4157.8, W 4153.9 in, mean azimuth +14.05 arcmin)', 'Nell & Ruggles 2014']))
    M['pyramids'] = []
    for a, (q, z0) in py.items():
        c = q.mean(0); M['pyramids'].append(dict(id=a, **meta[a], corners=dict(zip(('nw', 'ne', 'se', 'sw'), r2(q))), centre=r2([c])[0], base_ew=round(math.dist(q[0], q[1]), 3), base_ns=round(math.dist(q[0], q[3]), 3), azimuth_deg=round(math.degrees(math.atan2(*((q[0] - q[3]) * [1, -1]))), 4), base_alt=z0, apex_original=[*r2([c])[0], round(z0 + meta[a]['height_original'], 1)], top_now_alt=round(z0 + meta[a]['height_now'], 1)))
    Q = [('G1a', 'Pyramid of Hetepheres I', 1285, -684, 47.5, 30.1, 13., 51.84, 0), ('G1b', 'Pyramid of Meritites I', 1285, -626, 48., 30.5, 11., 51.84, -.25), ('G1c', 'Pyramid of Henutsen', 1284, -574, 44., 28., 17., 51.84, 0), ('G1d', 'Cult pyramid of Khufu', 1242, -593, 21.75, 13.8, 2.5, 51.84, 0), ('G2a', 'Cult pyramid of Khafre', 758, -219, 21., 15., 1., 53.1, .07),
         ('G3a', "Queen's pyramid III-a", 521, 119, 44.1, 28.4, 21., 52.1, .5), ('G3b', "Queen's pyramid III-b (stepped)", 474, 119, 31.2, 21., 17., None, .5), ('G3c', "Queen's pyramid III-c (stepped)", 428, 120, 31.6, 21., 16., None, .5), ('LG100', 'Tomb of Khentkaus I (two steps)', 1213, -76, 45.6, 17.5, 17.5, 74., 0)]
    M['small_pyramids'] = []
    for i, n, x, z, b, h0, h1, sl, az in Q:
        g = near(x, z); c = np.array(g.centroid.coords[0]); q = square(c, b, az); A, rg = ground(shapely.Polygon(q)); M['small_pyramids'].append(dict(id=i, name=n, centre=r2([c])[0], base=b, corners=r2(q), azimuth_deg=az, base_alt=A, terrain_range=rg, height_original=h0, height_now=h1, height_now_confidence='estimate' if i not in ('LG100',) else 'published', slope_deg=sl, outline_now=r2(np.asarray(g.exterior.coords)[:-1]) if g.geom_type == 'Polygon' else None))
    sp = max(shapely.get_parts(next(g for g, t in R if t.get('building') == 'sphinx')), key=lambda p: p.area); M['sphinx'] = dict(name='Great Sphinx', outline=r2(np.asarray(sp.exterior.coords)[:-1]), facing_deg=90, axis_z=-286.2, tail_x=1380.6, head_x=[1426, 1437], paws_x=1455.8, length=73.5, width=19.3, height=20.2, floor_alt=20.0, head_top_alt=40.2, head_width=[4.2, 10.3], note='body lies in a rock-cut enclosure (floor flat at 20 m in the pack terrain); head position from the widening of the OSM outline')
    T = []
    for n, x, z, h, note in (('Khafre funerary temple', 930, -365, 6, 'megalithic limestone core walls, roofless'), ('Khafre valley temple', 1486, -226, 12, 'red granite pillars 4.1 m high, walls up to about 12 m'), ('Sphinx temple', 1485, -279, 7.5, 'eroded limestone core blocks round a court'), ('Menkaure funerary temple', 609, 20, 7, 'limestone core walls'), ('Menkaure valley temple', 1300, 21, 1.5, 'mostly buried mud brick'), ('Amenhotep II temple', 1468, -321, 3, 'mud brick, low walls')):
        g = near(x, z, 12); q, w, h_, az = rect(g); A, rg = ground(g); T.append(dict(name=n, outline=r2(np.asarray(max(shapely.get_parts(g), key=lambda p: p.area).exterior.coords)[:-1]), rect=r2(q), size_ew=round(w, 1), size_ns=round(h_, 1), azimuth_deg=round(az, 2), base_alt=A, terrain_range=rg, wall_height=h, height_confidence='estimate', note=note))
    k = py['khufu'][0]; e = (k[1] + k[2]) / 2; T.append(dict(name='Khufu funerary temple', rect=r2([[e[0] + 10.1, e[1] - 26.2], [e[0] + 50.4, e[1] - 26.2], [e[0] + 50.4, e[1] + 26.2], [e[0] + 10.1, e[1] + 26.2]]), base_alt=ground(shapely.box(e[0] + 10, e[1] - 26, e[0] + 50, e[1] + 26))[0], wall_height=.3, note='only the black basalt pavement survives, 52.4 x 40.3 m, east of the pyramid axis', height_confidence='published plan')); M['temples'] = T
    def way(n, a, az, L, w, h, note): d = np.array([math.sin(math.radians(az)), -math.cos(math.radians(az))]); p = [np.array(a) + d * L * s for s in (0, .25, .5, .75, 1)]; return dict(name=n, line=r2(p), alt=[round(alt(*q), 2) for q in p], azimuth_deg=az, length=round(L, 1), width=w, height_above_ground=h, note=note)
    M['causeways'] = [way('Khafre causeway', (984.7, -359.4), 103.43, 492.5, 8.29, 1.0, 'azimuth and width surveyed (Nell & Ruggles); rock ridge with paving stones, best preserved near the valley temple'), way('Menkaure causeway', (667.2, 20.2), 89.17, 244, 8, .8, 'stone embankment about 800 ft long (Petrie), the rest was mud brick and is buried'), way('Khufu causeway', (1268.7, -721.5), 75.0, 188, 9, .3, 'foundation traces only, now a path')]
    M['boat_pits'] = [dict(name=n, rect=r2(rect(g)[0]), depth=8, open=True) for n, g in (('East pit north', near(1232, -782)), ('East pit south', near(1234, -657)), ('Causeway pit', near(1264, -599)))]; b = (k[2] + k[3]) / 2; M['boat_pits'] += [dict(name=n, rect=r2([[b[0] + u, b[1] + 17.5], [b[0] + u + 32.5, b[1] + 17.5], [b[0] + u + 32.5, b[1] + 22.7], [b[0] + u, b[1] + 22.7]]), depth=3.5, open=False, note=t) for n, u, t in (('South pit east', 8, 'site of the solar boat museum, dismantled in 2021; the boat is now in the Grand Egyptian Museum'), ('South pit west', -47, 'second boat, excavated'))]
    F_ = []; used = [shapely.Polygon(q) for q, _ in py.values()] + [shapely.Polygon(p['corners']).buffer(-4) for p in M['small_pyramids']] + [shapely.Polygon(t['rect']) for t in T] + [sp]
    for g, t in R:
        c = g.centroid
        if t.get('building') not in ('ruins', 'yes') or g.area > 6000 or g.area < 6 or any(u.contains(c) for u in used) or t.get('building') == 'yes' and not (t.get('tomb') or t.get('ruins')): continue
        x, z = c.x, c.y; f = 'east' if x > 1262 and -860 < z < -430 else 'south' if 975 < x < 1262 and -585 < z < -470 else 'west' if x < 985 and z < -470 else 'central' if 980 < x < 1460 and -430 < z < 0 else 'other'; q, w, h, az = rect(g); s = g.area; core = s > 330 and s / max(w * h, 1) > .8; A, rg = ground(g)
        F_.append(dict(field=f, rect=r2(q), outline=r2(np.asarray(max(shapely.get_parts(g), key=lambda p: p.area).exterior.coords)[:-1]) if s / max(w * h, 1) < .93 else None, size_ew=round(w, 1), size_ns=round(h, 1), azimuth_deg=round(az, 1), base_alt=A, terrain_range=rg, height=round((5.0 if f == 'east' else 4.6) if core else 3.2 if s > 150 else 2.2 if s > 60 else 1.6, 1), type='mastaba_core' if core else 'tomb_walls', **({'name': t.get('name:en') or t.get('name')} if t.get('name') else {})))
    M['mastabas'] = F_; g = [to_world(shapely.from_wkb(l[0])) for l in load_part('lines') if l[1].get('name:en') == 'Wall of the Crow']; M['walls'] = [dict(name='Wall of the Crow', line=r2(np.asarray(g[0].coords)), height=9.8, width=10.5, gate=dict(width=2.6, height=7), base_alt=round(alt(*g[0].centroid.coords[0]), 1), src='Lehner / AERA')]
    far = []; PY = [to_world(shapely.from_wkb(a[0])) for a in load_part('areas_near') if a[1].get('tomb') == 'pyramid' or 'pyramid' in (a[1].get('name:en') or '').lower() or a[1].get('building') == 'pyramid']
    for n, la, lo, b, h, s, k_ in (('Red Pyramid, Dahshur', 29.80861, 31.20611, 219.1, 104., 43.37, 'smooth'), ('Bent Pyramid, Dahshur', 29.79028, 31.20917, 189.4, 101.1, 54.0, 'bent: 54 deg to 47 m, then 43.4 deg; casing mostly intact'), ('Step Pyramid of Djoser, Saqqara', 29.87125, 31.21644, (121., 109.), 60., None, 'six steps'), ('Pyramid of Sahure, Abusir', 29.89778, 31.20333, 78.8, 36., None, 'collapsed core'), ('Pyramid of Neferirkare, Abusir', 29.89500, 31.20222, 105., 44.5, None, 'stepped core'), ('Pyramid of Niuserre, Abusir', 29.89583, 31.20361, 78.9, 35., None, 'stepped core')):
        x, z = map(float, F.from_lonlat(lo, la)); hit = [q for q in PY if math.hypot(q.centroid.x - x, q.centroid.y - z) < 90 and q.area > 1500]; src = 'OSM outline' if hit else 'approximate'
        if hit: q = min(hit, key=lambda q: math.hypot(q.centroid.x - x, q.centroid.y - z)); x, z = q.centroid.x, q.centroid.y
        far.append(dict(name=n, position_src=src, centre=[round(x, 1), round(z, 1)], base=b, height_now=h, slope_deg=s, shape=k_, base_alt=round(alt_far(x, z), 1)))
    M['far_pyramids'] = far
    M['meta'] = dict(datum='pack heights (EGM2008, Copernicus GLO-30). Khufu base 60.0; Khafre +10.11 and Menkaure +12.68 m from Vyse, quoted in Nell & Ruggles', frame='x east, z south of the landing target; corners are listed NW, NE, SE, SW', tie='survey squares placed by the OSM position of Khufu, absolute error about 1 m, relative error a few centimetres for the three main bases', azimuth='clockwise from north, side running N-S', sources=['Petrie 1883, The Pyramids and Temples of Gizeh, sections 13 and chapters 6-10', 'Dash 2015, The Great Pyramid\'s Footprint, AERAGRAM 16-2', 'Nell & Ruggles 2014, arXiv:1302.5622', 'German Wikipedia, Liste der aegyptischen Pyramiden (small pyramids, CC BY-SA)', 'OpenStreetMap contributors (outlines, ODbL)'])
    json.dump(M, open(D + '/monuments.json', 'w'), ensure_ascii=False, separators=(',', ':'), default=float); print({k: len(v) for k, v in M.items() if isinstance(v, list)}, os.path.getsize(D + '/monuments.json') // 1024, 'KB')
    for p in M['pyramids']: print(p['id'], p['corners'], p['base_ew'], p['base_ns'], p['azimuth_deg'], p['base_alt'])
    for p in M['small_pyramids']: print(p['id'], p['centre'], p['base_alt'], p['terrain_range'], end=' | ')
    print(); [print(t['name'], t.get('size_ew'), t.get('size_ns'), t['base_alt'], t.get('terrain_range'), end=' | ') for t in T]; print(); [print(c['name'], c['line'][0], c['line'][-1], c['alt'], end=' | ') for c in M['causeways']]; import collections; print(collections.Counter((m['field'], m['type']) for m in F_)); print([(f['name'], f['position_src'], f['centre'], round(float(f['base_alt']))) for f in far])


def alt_far(x, z): a = np.load(CACHE + '/ground30.npy', mmap_mode='r'); m = a.shape[0]; i, j = int(z / 30 + m / 2), int(x / 30 + m / 2); w = np.array(a[i - 9:i + 10, j - 9:j + 10]); return np.median(np.r_[w[0], w[-1], w[:, 0], w[:, -1]])


if __name__ == '__main__': main()
