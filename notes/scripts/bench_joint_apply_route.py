# Run: uv run python notes/scripts/bench_joint_apply_route.py <keys> <scratch db path>
# Q350: joint_apply() with a Python function per key, against one SQL CASE route per key.
# Both do the same task on the same tables, and both report per key.
#
# Task, as find_variants decides a ballot:
#   audit and cvr are required, flags is optional.
#   A key is a variant if its votes differ or flags has it, else a nonvariant.
#   Each output row is the joined row: id, precinct, audit votes, cvr votes.
#   Each table's residue is counted.

import os, random, sys, time
from daffodil.daf import Daf
from daffodil.keyedlist import KeyedList
from daffodil.sqldaf import SqlDaf

N: int = int(sys.argv[1])
DB: str = sys.argv[2]
if os.path.exists(DB):
    os.remove(DB)
SqlDaf.db_path = DB

# ---- Build the tables a batch at a time: 2% of keys only in audit, 2% only in cvr, 5% differ, 3% flagged.
random.seed(7)
cols = ['id', 'precinct', 'votes']
audit = cvr = flags = None
BATCH = 100_000
for start in range(0, N, BATCH):
    audit_lol, cvr_lol, flags_lol = [], [], []
    for i in range(start, min(N, start + BATCH)):
        key = f'b{i:08}'
        votes = f'{{"c1": {i % 5}, "c2": {i % 3}}}'
        r = random.random()
        if r < 0.02:
            audit_lol.append([key, f'p{i % 900}', votes])
            continue
        if r < 0.04:
            cvr_lol.append([key, f'p{i % 900}', votes])
            continue
        audit_lol.append([key, f'p{i % 900}', votes])
        cvr_lol.append([key, f'p{i % 900}', votes if r > 0.09 else '{"c1": 9}'])
        if random.random() < 0.03:
            flags_lol.append([key, 1])
    if audit is None:
        audit = SqlDaf.from_daf(Daf(cols=cols, keyfield='id', lol=audit_lol), name='audit')
        cvr = SqlDaf.from_daf(Daf(cols=cols, keyfield='id', lol=cvr_lol), name='cvr')
        flags = SqlDaf.from_daf(Daf(cols=['id', 'flag'], keyfield='id', lol=flags_lol), name='flags')
    else:
        audit.append(lol=audit_lol)
        cvr.append(lol=cvr_lol)
        flags.append(lol=flags_lol)
audit.conn.commit()

# ---- A: joint_apply() with a Python function per key
def route(key, rows):
    a, c, f = rows['audit'], rows['cvr'], rows['flags']
    out = 'variants' if (a['votes'] != c['votes'] or f is not None) else 'nonvariants'
    return {out: {'id': key, 'precinct': a['precinct'], 'audit_votes': a['votes'], 'cvr_votes': c['votes']}}

t0 = time.perf_counter()
outs, res = SqlDaf.joint_apply(KeyedList({'audit': audit, 'cvr': cvr, 'flags': flags}), route, ['audit', 'cvr'])
a_counts = {n: len(outs[n]) for n in outs.keys()} | {f'res_{n}': len(res[n]) for n in res.keys()}
t_py = time.perf_counter() - t0

# ---- B: one CASE per key into a TEMP route table, then one INSERT per output
c = audit.conn
t0 = time.perf_counter()
c.execute("""CREATE TEMP TABLE route AS
    SELECT a.id AS id,
           CASE WHEN a.votes != c.votes OR f.id IS NOT NULL THEN 'variants' ELSE 'nonvariants' END AS r
    FROM audit a JOIN cvr c ON c.id = a.id LEFT JOIN flags f ON f.id = a.id""")
c.execute("CREATE INDEX temp.route_id ON route(id)")
b_counts = {}
for out in ('variants', 'nonvariants'):
    c.execute(f"""CREATE TEMP TABLE out_{out} AS
        SELECT a.id, a.precinct, a.votes AS audit_votes, c.votes AS cvr_votes
        FROM route R JOIN audit a ON a.id = R.id JOIN cvr c ON c.id = R.id WHERE R.r = '{out}'""")
    b_counts[out] = c.execute(f"SELECT COUNT(*) FROM out_{out}").fetchone()[0]
for t in ('audit', 'cvr', 'flags'):
    b_counts[f'res_{t}'] = c.execute(f"SELECT COUNT(*) FROM {t} WHERE id NOT IN (SELECT id FROM route)").fetchone()[0]
t_sql = time.perf_counter() - t0

assert a_counts == b_counts, (a_counts, b_counts)
keys = len(audit)
print(f'keys in audit: {keys:,}   counts: {a_counts}')
print(f'{"form":28s} {"total s":>8s} {"us a key":>9s}')
print(f'{"Python function per key":28s} {t_py:8.2f} {t_py / keys * 1e6:9.1f}')
print(f'{"SQL CASE route":28s} {t_sql:8.2f} {t_sql / keys * 1e6:9.1f}')
