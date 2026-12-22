"""Downloads for the `alps` bake (swisstopo COG windows) into .cache/geo_alps/*.npy.  usage: alps_fetch.py dem|dsm|img"""
import sys, time, numpy as np
import alps_lib as A

DEM, DSM, IMG = 'ch.swisstopo.swissalti3d', 'ch.swisstopo.swisssurface3d-raster', 'ch.swisstopo.swissimage-dop10'
EPOCHS = (('2018', '2017'), ('2021', '2020'), ('2024', '2023'))


def save(name, m, e0, n1, res):
    np.save(A.cpath(name + '.npy'), m)
    A.json.dump(dict(e0=e0, n1=n1, res=res), open(A.cpath(name + '.json'), 'w'))


def load(name, mmap=None):
    j = A.json.load(open(A.cpath(name + '.json')))
    return np.load(A.cpath(name + '.npy'), mmap_mode=mmap), j['e0'], j['n1'], j['res']


def grab(coll, half, src, res, name, idx_half=17500, bands=1, years=None, workers=5):
    if A.os.path.exists(A.cpath(name + '.json')):
        return
    t = time.time()
    idx = A.stac_index(coll, idx_half)
    it = {}
    for en, d in idx.items():
        y = max(d) if years is None else next((y for y in years if y in d), None)
        if y:
            it[en] = A.pick(d[y], src)
    kw = dict(bands=3, dtype=np.uint8, fill=0) if bands == 3 else {}
    m, e0, n1, miss = A.cog_mosaic(it, res, half=half, workers=workers, **kw)
    save(name, m, e0, n1, res)
    print(name, m.shape, 'missing', len(miss), f'{time.time()-t:.0f}s', flush=True)


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'dem':
        grab(DEM, 1100, '0.5', 0.5, 'dem05')
        grab(DEM, 8400, '2', 2, 'dem2', workers=4)
        grab(DEM, 16900, '2', 4, 'dem4', workers=4)
    if w == 'dem16':
        grab(DEM, 33400, '2', 20, 'dem20', idx_half=33500, workers=4)
    if w == 'dsm':
        grab(DSM, 3200, '0.5', 0.5, 'dsm05', workers=3)
        grab(DSM, 16900, '0.5', 4, 'dsm4', workers=4)
    if w == 'img':
        for i, y in enumerate(EPOCHS):
            for half, res, src in ((270, 0.1, '0.1'), (530, 0.2, '0.1'), (1050, 0.4, '0.1'), (2100, 0.8, '0.1'), (4300, 2, '2')):
                grab(IMG, half, src, res, f'img{i}_{res}', bands=3, years=y, workers=3)
