"""One-at-a-time bake queue: waits for the downloads a level needs, bakes colour + aux, republishes pack.json. usage: canyon_queue.py [levels...]"""
import os, subprocess, sys, time
from canyon_src import C
here = os.path.dirname(os.path.abspath(__file__))
run = lambda *a: subprocess.run([sys.executable, '-W', 'ignore', os.path.join(here, 'canyon_bake.py'), *map(str, a)]).returncode
have = lambda n: os.path.exists(os.path.join(C, n))
need = {L: ([f'naip2023_{L:02d}_4096.npy', f'naip2021_{L:02d}_4096.npy'] if L <= 5 else [f's2_{L:02d}_4096.npy']) + ([] if L < 4 else [f'demss_{min(10, L + 1):02d}.npy']) for L in range(11)}
todo = [int(a) for a in sys.argv[1:]] or list(range(11))
hdone = False
while todo or not hdone:
    if not hdone and all(have(f'demss_{l:02d}.npy') for l in range(5, 11)) and have('s2_10_4096.npy'):
        print('height rc', run('height'), flush=True); hdone = True; run('pack')
    L = next((l for l in todo if all(have(n) for n in need[l]) and have(f'riv_{l:02d}.npy')), None)
    if L is None:
        time.sleep(10); continue
    print(L, 'rc', run('color', L), run('aux', L), flush=True)
    todo.remove(L); run('pack')
