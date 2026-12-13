"""Inventory of every local copy of the 4 scenarios x 5 LCDM chains used by the paper draft, with
the original chain each copy came from (read-only; nothing is copied or modified).

Writes data/SOURCES (tab-separated, one line per file):
  copy_dir  file  sha256  size  mtime  orig_path  orig_sha256  orig_size  orig_mtime  match
copy_dir is relative to the plots/ repo root. match = 'identical' when an original file with the same
name and sha256 exists, 'no-identical-original' otherwise (orig_* then describe the same-name file
in the most likely original folder, if any).

Usage (in a Slurm job, it hashes ~60 GB):
  python make_sources.py            # writes data/SOURCES, refuses to overwrite
  python make_sources.py --verify   # re-hash every file listed in data/SOURCES and compare
"""
import os
import sys
import glob
import time
import hashlib
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.dirname(HERE)
OUT = os.path.join(HERE, 'data', 'SOURCES')
NPROC = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))

CHAINS = ['baseline', 'limber', 'noRSD', 'hmcode20', 'limber_noRSD_hmcode20']
# scenario -> (survey prefix, local copy folders (relative to plots/), original chain folders)
APX = '/project/chihway/junzhou/cocoa_approx/Cocoa/projects'
CAS = '/project/chihway/junzhou/cocoa_caslake/Cocoa/projects'
SCEN = {
    'roman_real': ('roman',
                   ['contours_roman_real_lcdm/data', 'contours_roman_real_fourier_lcdm/data/real',
                    'FoM_all_lcdm/data/roman_real', 'contours_all_lcdm/data/roman_real'],
                   [APX + '/roman_real/chains', CAS + '/roman_real/chains']),
    'roman_fourier': ('roman',
                      ['contours_roman_fourier_lcdm/data', 'contours_roman_fourier_lcdm/data/legacy',
                       'contours_roman_real_fourier_lcdm/data/fourier',
                       'FoM_all_lcdm/data/roman_fourier', 'contours_all_lcdm/data/roman_fourier'],
                      [APX + '/roman_fourier/chains']),
    'lsst_real': ('lsst',
                  ['contours_lsst_real_lcdm/data', 'contours_lsst_real_fourier_lcdm/data/real',
                   'FoM_all_lcdm/data/lsst_real', 'contours_all_lcdm/data/lsst_real'],
                  [CAS + '/lsst_real/chains', APX + '/lsst_real/chains']),
    'lsst_fourier': ('lsst',
                     ['contours_lsst_fourier_lcdm/data', 'contours_lsst_fourier_lcdm/data/legacy',
                      'contours_lsst_real_fourier_lcdm/data/fourier',
                      'contours_lsst_real_fourier_lcdm/data/fourier/legacy',
                      'FoM_all_lcdm/data/lsst_fourier', 'contours_all_lcdm/data/lsst_fourier'],
                     [CAS + '/lsst_fourier/chains']),
}
FILE_PATTERNS = ['*.txt', 'input.yaml', 'updated.yaml', '.checkpoint', '.progress', '.covmat']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return path, h.hexdigest()


def stat(path):
    st = os.stat(path)
    return st.st_size, time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(st.st_mtime))


def files_in(d):
    out = []
    for pat in FILE_PATTERNS:
        out += sorted(glob.glob(os.path.join(d, pat)))
    return out


def chain_dirs(folder, prefix):
    """Chain folders <prefix>_lcdm_<chain>_mcmc[_legacy...] inside folder."""
    out = []
    for c in CHAINS:
        out += sorted(glob.glob(os.path.join(folder, f'{prefix}_lcdm_{c}_mcmc')) +
                      glob.glob(os.path.join(folder, f'{prefix}_lcdm_{c}_mcmc_legacy*')))
    return [d for d in out if os.path.isdir(d)]


def main():
    copies, originals = [], []
    for scen, (prefix, cfolders, ofolders) in SCEN.items():
        for f in cfolders:
            copies += chain_dirs(os.path.join(PLOTS, f), prefix)
        for f in ofolders:
            originals += chain_dirs(f, prefix)
    copies = sorted(set(copies))
    originals = sorted(set(originals))
    allfiles = [p for d in copies + originals for p in files_in(d)]
    print(f'{len(copies)} copy folders, {len(originals)} original folders, {len(allfiles)} files', flush=True)
    t0 = time.time()
    with Pool(NPROC) as pool:
        H = dict(pool.map(sha256, allfiles, chunksize=1))
    print(f'hashed in {time.time() - t0:.0f} s', flush=True)
    by_hash = {}
    for d in originals:
        for p in files_in(d):
            by_hash.setdefault((os.path.basename(p), H[p]), []).append(p)

    lines = ['# make_sources.py inventory, written ' + time.strftime('%Y-%m-%d %H:%M:%S') +
             f' (job {os.environ.get("SLURM_JOB_ID", "-")}); copies are referenced in place, nothing was copied',
             '\t'.join(['copy_dir', 'file', 'sha256', 'size', 'mtime', 'orig_path', 'orig_sha256',
                        'orig_size', 'orig_mtime', 'match'])]
    for d in copies:
        rel = os.path.relpath(d, PLOTS)
        name = os.path.basename(d)
        for p in files_in(d):
            fn = os.path.basename(p)
            size, mtime = stat(p)
            hits = by_hash.get((fn, H[p]), [])
            if hits:
                o = hits[0]
                match = 'identical' + (f' (also {len(hits) - 1} more)' if len(hits) > 1 else '')
            else:
                # same-name file in the same-name original folder, if any (for the record)
                cand = [os.path.join(od, fn) for od in originals if os.path.basename(od) == name
                        and os.path.exists(os.path.join(od, fn))]
                o = cand[0] if cand else None
                match = 'no-identical-original'
            if o:
                osz, omt = stat(o)
                lines.append('\t'.join([rel, fn, H[p], str(size), mtime, o, H[o], str(osz), omt, match]))
            else:
                lines.append('\t'.join([rel, fn, H[p], str(size), mtime, '-', '-', '-', '-', match]))
    # originals that no copy matches (for completeness)
    used = set(l.split('\t')[5] for l in lines[2:])
    for d in originals:
        for p in files_in(d):
            if p not in used:
                size, mtime = stat(p)
                lines.append('\t'.join(['-', os.path.basename(p), '-', '-', '-', p, H[p], str(size), mtime,
                                        'original-without-copy']))
    with open(OUT, 'x') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote', OUT, len(lines) - 2, 'lines')
    print('MAKE_SOURCES_RESULT: OK')


def verify():
    rows = [l.rstrip('\n').split('\t') for l in open(OUT) if not l.startswith('#')][1:]
    want = {}
    for r in rows:
        if r[0] != '-':
            want[os.path.join(PLOTS, r[0], r[1])] = r[2]
        if r[5] != '-':
            want[r[5]] = r[6]
    with Pool(NPROC) as pool:
        H = dict(pool.map(sha256, sorted(want), chunksize=1))
    bad = [p for p in want if H[p] != want[p]]
    print(f'verified {len(want)} files, {len(bad)} changed')
    for p in bad:
        print('CHANGED', p)
    print('VERIFY_RESULT:', 'OK' if not bad else 'CHANGED')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    if '--verify' in sys.argv:
        verify()
    else:
        if os.path.exists(OUT):
            sys.exit(f'{OUT} exists; refusing to overwrite')
        main()
