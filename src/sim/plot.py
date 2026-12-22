"""Curves of the traces written by `TRACE=<dir> node src/sim/sim.test.ts`.   plot.py <dir> <out.png>"""
import csv, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
sites = ["palm", "alps", "canyon", "everest"]
rows = [("agl", "height AGL, m"), ("fall", "fall rate, m/s"), ("horiz", "ground speed, m/s"), ("g", "felt load, g"),
        ("head", "head above horizon, °"), ("hr", "heart rate, bpm")]
INK, MUTED, LINE, GRID, SURF = "#0b0b0b", "#52514e", "#2a78d6", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(len(rows), len(sites), figsize=(17, 12), sharey="row", facecolor=SURF)
for c, s in enumerate(sites):
    d = list(csv.DictReader(open(f"{src}/{s}.csv")))
    t = [float(r["t"]) for r in d]
    change = [(t[i], d[i]["phase"]) for i in range(1, len(d)) if d[i]["phase"] != d[i - 1]["phase"]]
    for r, (key, label) in enumerate(rows):
        a = ax[r][c]
        a.set_facecolor(SURF)
        for x, _ in change:
            a.axvline(x, color=GRID, lw=1)
        a.plot(t, [float(q[key]) for q in d], color=LINE, lw=1.4)
        a.grid(axis="y", color=GRID, lw=0.6)
        for e in ("top", "right", "left"):
            a.spines[e].set_visible(False)
        a.spines["bottom"].set_color(GRID)
        a.tick_params(length=0)
        a.set_xlim(t[0], t[-1])
        if c == 0:
            a.set_ylabel(label)
        if r == 0:
            a.set_title(s, loc="left", color=INK, fontsize=11, pad=16)
            for x, p in change:
                if p in ("exit", "deploy", "landed"):
                    a.annotate(p, (x, 1), xycoords=("data", "axes fraction"), xytext=(0, 3), textcoords="offset points", color=MUTED, ha="right" if p == "landed" else "left", fontsize=7)
        if r == len(rows) - 1:
            a.set_xlabel("mission time, s")
fig.tight_layout()
fig.savefig(out, dpi=80)
