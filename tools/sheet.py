"""tools/sheet.py out.jpg cols img img ... : labelled contact sheet at 960 px per cell (or CELL=640)"""
import sys, os
from PIL import Image, ImageDraw
out, cols, fs = sys.argv[1], int(sys.argv[2]), [f for f in sys.argv[3:] if os.path.exists(f)]
w = int(os.environ.get('CELL', 1920 // cols)); h = w * 9 // 16; rows = -(-len(fs) // cols)
W = Image.new('RGB', (cols * w, rows * h))
for i, f in enumerate(fs):
    im = Image.open(f).convert('RGB'); im.thumbnail((w, h), Image.LANCZOS); W.paste(im, ((i % cols) * w, (i // cols) * h)); ImageDraw.Draw(W).text(((i % cols) * w + 6, (i // cols) * h + 4), os.path.basename(f)[:-4], fill=(255, 220, 80))
W.save(out, quality=88)
