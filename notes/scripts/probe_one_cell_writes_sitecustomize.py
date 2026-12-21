# Q373 probe: log each write of a list, tuple, dict or Daf into one cell selected by int or key.
# It changes no behavior. The log is Q373_LOG, one line per call site, with a count.
import os, traceback, atexit, collections
_LOG = os.environ.get('Q373_LOG')
if _LOG:
    try:
        from daffodil.daf import Daf
        _orig = Daf.__setitem__
        _seen = collections.Counter()
        def _probe(self, slice_spec, value):
            if (type(slice_spec) is tuple and len(slice_spec) == 2
                    and isinstance(slice_spec[0], (int, str)) and isinstance(slice_spec[1], (int, str))
                    and isinstance(value, (list, tuple, dict, Daf))):
                frames = [f for f in traceback.extract_stack()[:-1] if '/src/daffodil/' not in f.filename]
                site = frames[-1] if frames else None
                where = f'{site.filename}:{site.lineno}: {site.line}' if site else '?'
                _seen[(where, type(value).__name__, len(value))] += 1
            return _orig(self, slice_spec, value)
        Daf.__setitem__ = _probe
        def _dump():
            with open(_LOG, 'a') as fh:
                for (where, tname, n), count in _seen.items():
                    fh.write(f'{count}x {tname} len {n}: {where}\n')
        atexit.register(_dump)
    except Exception as exc_info:
        print('Q373 probe not installed:', exc_info)
