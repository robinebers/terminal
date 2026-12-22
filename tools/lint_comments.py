"""Finds code that a // comment has swallowed: a trailing comment that itself contains statements. Run after scripted edits."""
import re, sys, glob
bad = 0
for f in sys.argv[1:] or glob.glob('src/**/*.ts', recursive=True) + glob.glob('tools/*.mjs') + glob.glob('src/**/tools/*.mjs', recursive=True):
    for n, l in enumerate(open(f), 1):
        m = re.search(r'(?<![:"\'`/\\])//(?!/)(.*)$', l)
        if m and (re.search(r';\s*(const|let|var|return|if|for|this\.|\w+(\.\w+)*\s*=[^=]|\w+\()', m.group(1)) or re.search(r'\bthis\.\w+(\.\w+)*\s*[+*-]?=[^=]|\bconst \w+\s*=|;\s*\}\s*$|\bawait \w+(\.\w+)*\(', m.group(1))) and l[:m.start()].strip():
            bad += 1; print(f'{f}:{n}: swallowed? {m.group(1).strip()[:140]}')
print('comment lint:', bad, 'suspicious'); sys.exit(1 if bad else 0)
