"""Rigging helpers shared by life_fauna.py and life_giza.py: smooth weights for four-legged bodies, bird rigs from an armature."""
from life_lib import *
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
QUAD = ['body', 'neck', 'head', 'tail', 'fl', 'fl2', 'fr', 'fr2', 'hl', 'hl2', 'hr', 'hr2', 'ear_l', 'ear_r']
def quad_rig(s, J, k):
    """weights for a four-legged body facing +Y from joint positions (Blender axes)"""
    P = s.P.reshape(-1, 3); n = len(P); W = np.zeros((n, len(QUAD)), np.float32); x, y, z = P.T; I = {q: i for i, q in enumerate(QUAD)}; d = J['head'] - J['neck']; d2 = d @ d
    t = ((P - J['neck']) @ d) / d2; nk = ss(-.28, .22, t) * (z > J['fl2'][2]); hd = ss(.78, 1.0, t) * (z > J['fl2'][2]); W[:, I['head']] = hd * nk; W[:, I['neck']] = nk * (1 - hd); W[:, 0] = 1 - nk
    tl = (y < J['tail'][1] - .02 * k) & (np.abs(x) < .10 * k); q = ss(0, .06 * k, J['tail'][1] - y) * tl; W *= (1 - q)[:, None]; W[:, I['tail']] = q
    for a, sx, y0 in (('fl', -1, J['fl'][1]), ('fr', 1, J['fr'][1]), ('hl', -1, J['hl'][1]), ('hr', 1, J['hr'][1])):
        m = (x * sx > 0) & (np.abs(y - y0) < .36 * k) & ~tl & (nk < .5); up = ss(J[a][2] + .02 * k, J[a][2] - .24 * k, z) * m; lo = ss(J[a + '2'][2] + .05 * k, J[a + '2'][2] - .05 * k, z) * m; W *= (1 - up)[:, None]; W[:, I[a]] = up * (1 - lo); W[:, I[a + '2']] = up * lo
    o = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, o, 1); w /= w.sum(1, keepdims=True); s.J = o.reshape(-1, 3, 4); s.W = w.reshape(-1, 3, 4).astype(np.float32); return s
def conv(p): return [round(float(v), 4) for v in (p[0], p[2], -p[1])]

def joints_from(s, H, neck, head, tail, fy, hy, wx, top=.52, knee=.27): return {k: np.array(v, float) for k, v in dict(body=(0, 0, H * .62), neck=neck, head=head, tail=tail, fl=(-wx, fy, H * top), fl2=(-wx, fy, H * knee), fr=(wx, fy, H * top), fr2=(wx, fy, H * knee), hl=(-wx, hy, H * top), hl2=(-wx, hy, H * knee), hr=(wx, hy, H * top), hr2=(wx, hy, H * knee), ear_l=head, ear_r=head).items()}

BIRD = ['body', 'chest', 'neck', 'head', 'tail', 'l1', 'l2', 'l3', 'l4', 'r1', 'r2', 'r3', 'r4']
def bird(slug, names, span):
    """names: rig bone -> BIRD joint; returns 3 LODs (span along X, flying +Y) and joint origins"""
    out = []; J = None
    for t in (1500, 420, 90):
        obs = load(slug); arm = next(o for o in bpy.context.scene.objects if o.type == 'ARMATURE'); par = {b.name: b.parent.name if b.parent else None for b in arm.data.bones}; sk = {}
        for b in par:
            q = b
            while q is not None and q not in names: q = par[q]
            sk[b] = BIRD.index(names[q]) if q else 0
        o = max(obs, key=lambda q: len(q.data.polygons)); M = arm.matrix_world; s = soup(o, t, None, 0, skin=sk, angle=70); J = {names[b.name]: np.array((M @ b.head_local)[:]) for b in arm.data.bones if b.name in names}; out.append(s)
    return out, J
def orient_bird(L, J, span):
    P = L[0].P.reshape(-1, 3); r = J['r3'] - J['l3']; r /= np.linalg.norm(r); f = J['head'] - J['tail']; f -= r * (f @ r); f /= np.linalg.norm(f); u = np.cross(r, f); R = np.eye(4); R[:3, :3] = np.stack([r, f, u]); w = P @ r; k = span / (w.max() - w.min()); c = J['chest']; T = np.eye(4); T[:3, 3] = -c; M = np.diag([k, k, k, 1]) @ R @ T; return [s.xf(M) for s in L], {q: (M @ np.r_[v, 1])[:3] for q, v in J.items()}
