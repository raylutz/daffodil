# Q374 probe: log each write of a list or Daf to a range whose size the rule of Q374 a) would refuse.
# It changes no behavior. The log is Q374_LOG, one line per call site, with a count.
# Every write of a list or Daf to a range is also counted, by shape, in the same log.
import os, traceback, atexit, collections
from collections.abc import Sequence
_LOG = os.environ.get('Q374_LOG')

def size_error(num_irows, num_icols, row_len, value, is_one_cell, Daf):
    """ The reason the rule refuses the write, or None. """
    if is_one_cell or isinstance(value, dict):
        return None
    if isinstance(value, Daf):
        want = (num_irows, num_icols or row_len)
        return None if value.shape() == want else f'Daf {value.shape()} into {want}'
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return None
    n = len(value)
    is_lol = n > 0 and all(isinstance(v, list) for v in value)
    if num_icols == 0 and num_irows == 1:
        return None if n == row_len else f'one whole row of {row_len} given {n}'
    if num_icols == 0 or (num_irows != 1 and num_icols > 1):
        width = num_icols or row_len
        if is_lol and num_irows != 1:
            ok = n == num_irows and all(len(v) == width for v in value)
            return None if ok else f'lol {n}x{[len(v) for v in value][:3]} into {num_irows}x{width}'
        if num_irows == 0 and n == 0:
            return None
        return None if n == width else f'flat {n} repeated into rows of {width}'
    if num_irows == 1:
        return None if n == num_icols else f'along a row of {num_icols} given {n}'
    return None if n == num_irows else f'along a column of {num_irows} given {n}'

if _LOG:
    try:
        from daffodil.daf import Daf
        from daffodil.lib import daf_utils
        _orig = Daf.set_irows_icols
        _bad = collections.Counter()
        _all = collections.Counter()
        def _probe(self, irows, icols, value):
            try:
                is_one_cell = type(irows) is int and type(icols) is int
                num_irows = daf_utils.len_rowcol_spec(irows if irows is not None else [], self.num_rows())
                num_icols = daf_utils.len_rowcol_spec(icols if icols is not None else [], self.num_cols())
                listy = isinstance(value, Daf) or (isinstance(value, Sequence) and not isinstance(value, (str, bytes)))
                if listy and not is_one_cell:
                    frames = [f for f in traceback.extract_stack()[:-1] if '/src/daffodil/' not in f.filename]
                    site = frames[-1] if frames else None
                    where = f'{site.filename}:{site.lineno}: {site.line}' if site else '?'
                    _all[(where, num_irows == 1, num_icols)] += 1
                    why = size_error(num_irows, num_icols, self.num_cols(), value, is_one_cell, Daf)
                    if why:
                        _bad[(where, why)] += 1
            except Exception as exc_info:
                _bad[('probe error', repr(exc_info))] += 1
            return _orig(self, irows, icols, value)
        Daf.set_irows_icols = _probe

        try:
            from daffodil.sqldaf import SqlDaf
            _orig_s = SqlDaf.__setitem__
            def _probe_s(self, slice_spec, value):
                try:
                    rows_sel = slice_spec[0] if isinstance(slice_spec, tuple) and len(slice_spec) == 2 else slice_spec
                    cols_sel = slice_spec[1] if isinstance(slice_spec, tuple) and len(slice_spec) == 2 else slice(None)
                    why = None
                    if isinstance(value, (list, tuple)):
                        if rows_sel == slice(None) and isinstance(cols_sel, str):
                            n_rows = len(self)
                            why = None if len(value) == n_rows else f'SqlDaf column of {n_rows} given {len(value)}'
                        elif isinstance(rows_sel, str) and cols_sel == slice(None):
                            why = None if len(value) == len(self.hd) else f'SqlDaf row of {len(self.hd)} given {len(value)}'
                        frames = [f for f in traceback.extract_stack()[:-1] if '/src/daffodil/' not in f.filename]
                        site = frames[-1] if frames else None
                        where = f'{site.filename}:{site.lineno}: {site.line}' if site else '?'
                        _all[(where, 'sqldaf', str(cols_sel))] += 1
                        if why:
                            _bad[(where, why)] += 1
                except Exception as exc_info:
                    _bad[('probe error sqldaf', repr(exc_info))] += 1
                return _orig_s(self, slice_spec, value)
            SqlDaf.__setitem__ = _probe_s
        except Exception as exc_info:
            print('Q374 SqlDaf probe not installed:', exc_info)
        def _dump():
            with open(_LOG, 'a') as fh:
                for (where, why), count in _bad.items():
                    fh.write(f'REFUSED {count}x {why}: {where}\n')
                for (where, one_row, ncols), count in _all.items():
                    fh.write(f'all {count}x one_row={one_row} num_icols={ncols}: {where}\n')
        atexit.register(_dump)
    except Exception as exc_info:
        print('Q374 probe not installed:', exc_info)
