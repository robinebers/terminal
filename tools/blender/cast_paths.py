"""Landmarks and harness routing, shared by the suit simulation (pressure zones) and the harness builder."""
import numpy as np
from mathutils import Vector


def joints(rig):
    return {b.name: b.head_local.copy() for b in rig.data.bones}


def H(rig):
    """approximate stature from the head bone"""
    return rig.data.bones['head'].tail_local.z * (1.807 / 1.813)


def routes(rig):
    """Guide polylines for the RIGHT side (x>0) as rays: (point, direction to shoot along towards the body).
    Everything is relative to joints so that male and female builds share it."""
    J = joints(rig); h = H(rig) / 1.80
    sh, hip, neck, s3, pel = J['upperarm_r'], J['thigh_r'], J['neck_01'], J['spine_03'], J['pelvis']
    zs = sh.z + .035 * h                          # 3-ring height
    zh = hip.z + .055 * h                         # hip ring height
    xs, xh = sh.x * .60, hip.x * 1.28
    F = Vector((0, -1, 0))                         # shoot from the front to the back
    y = .6
    mlw = [(Vector((xs, y, zs)), F), (Vector((xs * 1.0, y, zs - .07 * h)), F), (Vector((xs * 1.02, y, (zs * .62 + zh * .38))), F),
           (Vector((xs * .35 + xh * .65, y, (zs * .3 + zh * .7))), F), (Vector((xh, y, zh)), F)]
    zc = zs * .70 + zh * .30
    chest = [(Vector((x, y, zc - .004 * h * (1 - (x / xs) ** 2))), F) for x in np.linspace(-xs * 1.02, xs * 1.02, 9)]
    # over the shoulder: riser + yoke
    yoke = [(Vector((xs, y, zs)), F), (Vector((xs * .97, sh.y + .035 * h + .30, zs + .02 * h + .36)), Vector((0, -.64, -.768))), (Vector((xs * .92, sh.y - .005, zs + .5)), Vector((0, 0, -1))),
            (Vector((xs * .86, -.4, zs + .22)), Vector((0, .75, -.66))), (Vector((xs * .8, -.6, zs - .03)), Vector((0, 1, 0)))]
    lateral = [(Vector((xh, y, zh)), F), (Vector((.5, .25, zh + .012 * h)), Vector((-1, -.42, 0))), (Vector((.6, -.02, zh + .022 * h)), Vector((-1, 0, 0))),
               (Vector((.45, -.35, zh + .03 * h)), Vector((-1, .8, 0)))]
    # leg strap: closed loop round the thigh, high outside, low in the groin
    c = hip.lerp(J['calf_r'], .13)
    leg = []
    for a in np.linspace(0, 2 * np.pi, 21)[:-1]:   # 0 = front, pi/2 = outside, pi = back, 3pi/2 = inside
        d = Vector((np.sin(a), np.cos(a), 0))
        w = np.angle(np.exp(1j * (a - .42)))
        dz = .034 * np.cos(a) + .060 * np.sin(a) - .022 + .066 * np.exp(-(w / .55) ** 2)
        leg.append((Vector((c.x, c.y, c.z + dz * h)), d, 'out'))
    return dict(mlw=mlw, chest=chest, yoke=yoke, lateral=lateral, leg=leg), dict(h=h, zs=zs, zh=zh, zc=zc, xs=xs, xh=xh)


def project(route, bvh, offset=0.0):
    """Shoot the guides onto a surface. Returns points and surface normals."""
    pts, nrm = [], []
    for g in route:
        p, d = g[0], g[1]
        if len(g) == 3:                            # from inside a limb outwards; restart from outside so we meet the outer skin
            q = p + d * .22
            hit, n, _, _ = bvh.ray_cast(p, d, .22)
        else:
            hit, n, _, _ = bvh.ray_cast(p, d)
        if hit is None:
            hit, n, _, _ = bvh.find_nearest(p + d * .1)
        if n.dot(d) > 0 and len(g) == 2: n = -n
        if len(g) == 3 and n.dot(d) < 0: n = -n
        pts.append(hit + n * offset); nrm.append(n)
    return pts, nrm


def resample(P, n, closed=False):
    P = np.array([tuple(p) for p in P], float)
    if closed: P = np.vstack([P, P[:1]])
    # Catmull-Rom densify, then arc length
    Q = []
    m = len(P)
    for i in range(m - 1):
        p0 = P[i - 1] if i > 0 else (P[m - 2] if closed else 2 * P[0] - P[1])
        p3 = P[i + 2] if i + 2 < m else (P[1] if closed else 2 * P[-1] - P[-2])
        p1, p2 = P[i], P[i + 1]
        for t in np.linspace(0, 1, 16, endpoint=False):
            Q.append(.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    Q.append(P[-1]); Q = np.array(Q)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, Q[:, k]) for k in range(Q.shape[1])], 1)


def strap_distance(rig, c, bvh):
    from mathutils.kdtree import KDTree
    R, _ = routes(rig)
    pts = []
    for k, r in R.items():
        p, _n = project(r, bvh)
        q = resample(p, 160, closed=(k == 'leg'))
        pts.append(q)
        if k != 'chest': pts.append(q * [-1, 1, 1])
    pts = np.vstack(pts); kd = KDTree(len(pts))
    for i, p in enumerate(pts): kd.insert(p, i)
    kd.balance()
    return np.array([kd.find(q)[2] for q in c])
