# Q374: writes to a range, daf[rows, cols] = value or daf[rows] = value, with a slice or a list in a selector,
# in a repo's .py files. Prints each one whose value is not a plain literal.
import os, re, subprocess, sys
pat = re.compile(r'^\s*([A-Za-z_][\w.]*daf)\[(.+)\]\s*=(?!=)\s*(.*)$')
plain = re.compile(r"""^(-?\d+(\.\d+)?|'[^']*'|"[^"]*"|True|False|None|NULL|int\(.*\)|str\(.*\)|float\(.*\))\s*(#.*)?$""")
for repo in sys.argv[1:]:
    files = subprocess.run(['git', '-C', repo, 'ls-files', '*.py'], capture_output=True, text=True,
                           env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'}).stdout.split()
    hits = shown = 0
    for f in files:
        try:
            lines = open(os.path.join(repo, f), errors='replace').read().split('\n')
        except OSError:
            continue
        for n, line in enumerate(lines, 1):
            m = pat.match(line)
            if not m or line.lstrip().startswith('#'):
                continue
            obj, sel, v = m.groups()
            if ':' not in sel and '[' not in sel and ',' in sel:
                continue                                      # one cell
            hits += 1
            if not plain.match(v):
                shown += 1
                print(f'{repo}/{f}:{n}: {line.strip()[:170]}')
    print(f'== {repo}: {len(files)} files, {hits} range writes, {shown} not plain', file=sys.stderr)
