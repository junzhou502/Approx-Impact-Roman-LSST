"""Compare every number in two results.json files (e.g. plot.py vs notebook_run/ from plot.ipynb).

Usage: python compare_runs.py A.json B.json [--subset]
--subset: only the keys present in A are compared (B may contain additional keys), e.g. A = the
results.json of an earlier commit and B = a rerun that added new sections.
"""
import json
import math
import sys

SUBSET = '--subset' in sys.argv
a = json.load(open(sys.argv[1]))
b = json.load(open(sys.argv[2]))
stats = dict(n=0, exact=0, max_abs=0.0, max_rel=0.0, mismatched_keys=[])


def walk(x, y, path):
    if isinstance(x, dict) and isinstance(y, dict):
        if (not set(x) <= set(y)) if SUBSET else (set(x) != set(y)):
            stats['mismatched_keys'].append(path)
        for k in set(x) & set(y):
            walk(x[k], y[k], path + '/' + str(k))
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            stats['mismatched_keys'].append(path)
        for i, (u, v) in enumerate(zip(x, y)):
            walk(u, v, path + f'[{i}]')
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
        stats['n'] += 1
        if x == y or (isinstance(x, float) and math.isnan(x) and math.isnan(y)):
            stats['exact'] += 1
            return
        d = abs(x - y)
        stats['max_abs'] = max(stats['max_abs'], d)
        stats['max_rel'] = max(stats['max_rel'], d / max(abs(x), abs(y)))
        print('DIFF', path, x, y)
    elif x != y:
        stats['mismatched_keys'].append(path + f' ({x!r} != {y!r})')


walk(a, b, '')
print(stats)
ok = stats['n'] > 0 and stats['exact'] == stats['n'] and not stats['mismatched_keys']
print('COMPARE_RESULT:', 'IDENTICAL' if ok else 'DIFFERENT')
sys.exit(0 if ok else 1)
