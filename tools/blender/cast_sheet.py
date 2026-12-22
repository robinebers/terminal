"""Contact sheet: python cast_sheet.py out.jpg height img..."""
import sys
from PIL import Image
o, h, f = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
ims = [Image.open(p).convert('RGB') for p in f]; ims = [i.resize((int(i.width * h / i.height), h), Image.LANCZOS) for i in ims]
s = Image.new('RGB', (sum(i.width for i in ims), h)); x = 0
for i in ims: s.paste(i, (x, 0)); x += i.width
s.save(o, quality=90)
