#!/usr/bin/env python
"""Replace the four pre-final snapshot chain copies in data/ by copies of the final, converged chains.

Task analysis-choice-final-chains-20261216 (user decision D10, 2026-12-16).

The figure audit (../paper_chain_inventory/figure_audit.md) found that four of the six chain copies read by
plot.ipynb were taken on 2026-02-02, before those runs finished: every .txt is a byte prefix of the final
original and the copied .checkpoint says converged: false. This script
  1. moves those four folders (unchanged) into data/_snapshots_20261216/ (and keeps a copy of the current
     plot.ipynb there, because its working-tree state is not committed),
  2. copies the final chain folders (1..4.txt, .checkpoint, .progress, .covmat, input.yaml, updated.yaml)
     to the paths plot.ipynb reads (data/<chain_name>/), without preserving mtimes, so that no getdist
     pickle made from the snapshots can look newer than the copies,
  3. checks sha256(copy) == sha256(original) and converged: true for every final copy, and that each
     snapshot .txt is still a byte prefix of its final original,
  4. writes data/SOURCES for all six chains (and the snapshots).
It refuses to run if data/_snapshots_20261216/ or data/SOURCES already exists. Nothing outside this folder
is written; the originals are only read.
"""
import os, sys, shutil, hashlib, datetime as dt
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
SNAP = os.path.join(DATA, '_snapshots_20261216')
APPROX = '/project/chihway/junzhou/cocoa_approx/Cocoa/projects/roman_real/chains'
CAS = '/project/chihway/junzhou/cocoa_caslake/Cocoa/projects/roman_real/chains'
FINAL = {  # chain folder name in data/ -> original final folder
    'roman_lcdm_baseline_mcmc': f'{APPROX}/roman_lcdm_baseline_mcmc',
    'roman_les_lcdm_baseline_mcmc': f'{APPROX}/roman_les_lcdm_baseline_mcmc',
    'roman_lcdm_SRDmask_mcmc': f'{CAS}/roman_lcdm_SRDmask_mcmc',
    'roman_les_lcdm_SRDmask_mcmc': f'{APPROX}/roman_les_lcdm_SRDmask_mcmc',
}
UNCHANGED = {  # already byte-identical copies of converged chains (figure audit); only recorded in SOURCES
    'roman_tim_lcdm_baseline_mcmc': f'{CAS}/roman_tim_lcdm_baseline_mcmc',
    'roman_tim_SRDlike_lcdm_baseline_mcmc': f'{CAS}/roman_tim_SRDlike_lcdm_baseline_mcmc',
}
FILES = ['1.txt', '2.txt', '3.txt', '4.txt', '.checkpoint', '.progress', '.covmat', 'input.yaml', 'updated.yaml']


def sha256(p, nbytes=None):
    h = hashlib.sha256()
    left = nbytes
    with open(p, 'rb') as f:
        while True:
            n = 1 << 22 if left is None else min(1 << 22, left)
            if n == 0:
                break
            b = f.read(n)
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def mtime(p):
    return dt.datetime.fromtimestamp(os.stat(p).st_mtime).astimezone().isoformat(timespec='seconds')


def converged(p):
    return bool(yaml.safe_load(open(p))['sampler']['mcmc']['converged'])


def main():
    ok = True
    now = dt.datetime.now().astimezone().isoformat(timespec='seconds')
    for p in (SNAP, os.path.join(DATA, 'SOURCES')):
        if os.path.exists(p):
            sys.exit(f'refusing: {p} exists')
    for name, orig in {**FINAL, **UNCHANGED}.items():
        for f in FILES:
            if not os.path.isfile(f'{orig}/{f}'):
                sys.exit(f'missing original {orig}/{f}')
    rows = []
    os.makedirs(SNAP)
    shutil.copyfile(os.path.join(HERE, 'plot.ipynb'), os.path.join(SNAP, 'plot.ipynb'))
    print(f'copied plot.ipynb (working-tree state, sha256 {sha256(os.path.join(HERE, "plot.ipynb"))}) to {SNAP}/plot.ipynb')
    for name, orig in FINAL.items():
        src, dst_snap = os.path.join(DATA, name), os.path.join(SNAP, name)
        if converged(f'{src}/.checkpoint'):
            print(f'WARNING {name}: current copy is not flagged converged: false; moving it anyway')
        os.rename(src, dst_snap)  # same file system: a move, nothing rewritten
        print(f'moved {src} -> {dst_snap}')
        for f in sorted(os.listdir(dst_snap)):
            p = os.path.join(dst_snap, f)
            r = dict(copy_dir=os.path.relpath(dst_snap, HERE), file=f, sha256=sha256(p), size=os.path.getsize(p),
                     mtime=mtime(p), orig_path=f'{orig}/{f}' if os.path.exists(f'{orig}/{f}') else '-', copied='2026-02-02 (snapshot)')
            if f.endswith('.txt') and r['orig_path'] != '-':
                pref = sha256(r['orig_path'], r['size']) == r['sha256']
                r['match'] = 'byte prefix of original' if pref else 'NOT a prefix of original'
                ok &= pref
            else:
                r['match'] = 'snapshot (pre-final)'
            o = r['orig_path']
            r.update(orig_sha256=sha256(o) if o != '-' else '-', orig_size=os.path.getsize(o) if o != '-' else '-',
                     orig_mtime=mtime(o) if o != '-' else '-')
            rows.append(r)
        os.makedirs(src)
        for f in FILES:
            o, c = f'{orig}/{f}', f'{src}/{f}'
            shutil.copyfile(o, c)  # no copystat: the copy gets the copy time as mtime (see docstring)
            so, sc = sha256(o), sha256(c)
            same = so == sc and os.path.getsize(o) == os.path.getsize(c)
            ok &= same
            rows.append(dict(copy_dir=os.path.relpath(src, HERE), file=f, sha256=sc, size=os.path.getsize(c), mtime=mtime(c),
                             orig_path=o, orig_sha256=so, orig_size=os.path.getsize(o), orig_mtime=mtime(o), copied=now,
                             match='identical' if same else 'DIFFERENT'))
        cv = converged(f'{src}/.checkpoint')
        ok &= cv
        print(f'copied {orig} -> {src}: sha256 identical={all(r["match"] == "identical" for r in rows if r["copy_dir"].endswith(name) and "_snapshots" not in r["copy_dir"])}, converged={cv}')
    for name, orig in UNCHANGED.items():
        src = os.path.join(DATA, name)
        for f in FILES:
            o, c = f'{orig}/{f}', f'{src}/{f}'
            so, sc = sha256(o), sha256(c)
            same = so == sc
            ok &= same
            rows.append(dict(copy_dir=os.path.relpath(src, HERE), file=f, sha256=sc, size=os.path.getsize(c), mtime=mtime(c),
                             orig_path=o, orig_sha256=so, orig_size=os.path.getsize(o), orig_mtime=mtime(o),
                             copied='2026-03-31 (folder date; earlier copy, unchanged)', match='identical' if same else 'DIFFERENT'))
        cv = converged(f'{src}/.checkpoint')
        ok &= cv
        print(f'checked unchanged {src}: sha256 identical to {orig}: {all(r["match"] == "identical" for r in rows if r["copy_dir"].endswith(name))}, converged={cv}')
    cols = ['copy_dir', 'file', 'sha256', 'size', 'mtime', 'orig_path', 'orig_sha256', 'orig_size', 'orig_mtime', 'copied', 'match']
    with open(os.path.join(DATA, 'SOURCES'), 'w') as f:
        f.write(f'# copy_final_chains.py, written {now} (job {os.environ.get("SLURM_JOB_ID")}); task analysis-choice-final-chains-20261216\n')
        f.write('# the 6 chains read by plot.ipynb are data/<name>/; data/_snapshots_20261216/ keeps the pre-final copies used for the\n')
        f.write('# paper figure until 2026-12-16 (their .txt are byte prefixes of the originals). mtime = file mtime of the copy.\n')
        f.write('\t'.join(cols) + '\n')
        for r in rows:
            f.write('\t'.join(str(r[c]) for c in cols) + '\n')
    print(f'wrote data/SOURCES ({len(rows)} rows)')
    print(f'COPY_RESULT: {"OK" if ok else "FAILED"}')


if __name__ == '__main__':
    main()
