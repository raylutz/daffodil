# Q373: one-cell writes, daf[a, b] = value, with no slice in either selector, in a repo's .py files.
# Prints each hit whose target name ends in daf, or whose value may be a list or dict.
import os, re, subprocess, sys
pat = re.compile(r'^\s*([A-Za-z_][\w.]*)\[([^\[\]]+?),\s*([^\[\]]+?)\]\s*=(?!=)\s*(.*)$')
plain = re.compile(r"""^(-?\d+(\.\d+)?|'[^']*'|"[^"]*"|True|False|None|NULL|int\(.*\)|str\(.*\)|float\(.*\)|f'.*'|f".*")\s*(#.*)?$""")
for repo in sys.argv[1:]:
    files = subprocess.run(['git', '-C', repo, 'ls-files', '*.py'], capture_output=True, text=True,
                           env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'}).stdout.split()
    hits = 0
    for f in files:
        try:
            lines = open(os.path.join(repo, f), errors='replace').read().split('\n')
        except OSError:
            continue
        for n, line in enumerate(lines, 1):
            m = pat.match(line)
            if not m or line.lstrip().startswith('#'):
                continue
            obj, r, c, v = m.groups()
            if ':' in r or ':' in c or '...' in r:
                continue
            hits += 1
            listy = v.startswith(('[', '{')) or 'to_list' in v or 'list(' in v or v.endswith(('_ls', '_la', '_li', '_da', '_lod', '_dict'))
            if obj.endswith('daf') or listy:
                if not plain.match(v) or listy:
                    print(f'{repo}/{f}:{n}: {line.strip()[:150]}')
    print(f'== {repo}: {len(files)} files, {hits} one-cell writes', file=sys.stderr)
