"""Mean baked AO per material of an exported GLB: values near 0 mean inside-out normals.  cast_ao.py [glb...]"""
import json, struct, sys, os, collections
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'public/assets/cast'))
for f in sys.argv[1:] or ['cast_m', 'cast_f', 'cast_m_cold', 'cast_f_cold']:
    b = open(f'{R}/{f}.glb', 'rb').read(); jl = struct.unpack_from('<I', b, 12)[0]; j = json.loads(b[20:20 + jl]); off = 28 + jl; M = json.load(open(f'{R}/{f}.json'))['materials']; c = collections.defaultdict(list)
    for m in j['meshes']:
        if m['name'].endswith('lod1'): continue
        for p in m['primitives']:
            v = j['bufferViews'][j['accessors'][p['attributes']['COLOR_0']]['bufferView']]; d = b[off + v['byteOffset']:off + v['byteOffset'] + v['byteLength']]
            for i in range(0, len(d), 4): c[M[d[i + 2]]].append(d[i])
    q = {k: sum(x) // len(x) for k, x in c.items()}; print(f, 'LOW:', {k: v for k, v in q.items() if v < 60}, 'ok:', {k: v for k, v in q.items() if v >= 60})
