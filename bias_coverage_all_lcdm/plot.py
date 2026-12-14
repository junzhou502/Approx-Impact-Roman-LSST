# %% [markdown]
# # Coverage-calibrated bias significance and FoM for all LCDM approximation chains
#
# Task `bias-coverage-all-lcdm-20261212`.
#
# **Question.** The paper draft (`paper-accurate-modeling/main.tex`, Table `tab:dv-chi2-bias`
# lines 584-589, text lines 620 and 636) quotes, for four scenarios (Roman-Real, Roman-Harmonic,
# Rubin-Real, Rubin-Harmonic), the $\Omega_\mathrm{m}$-$S_8$ bias significance of four modelling
# approximations (`Limber`, `noRSD`, `HMCode`, `Limber+noRSD+HMCode`) relative to the `Baseline`
# chain, the bias of the `Baseline` posterior mean relative to the fiducial cosmology, and the
# `Baseline` Figure of Merit (FoM). The bias numbers are the raw Mahalanobis distance
# $r=\sqrt{\Delta\mu^T C^{-1}\Delta\mu}$, which is *not* coverage-calibrated: $r=1$ does not mean
# that the shifted mean sits on the 68% contour of a 2D posterior.
#
# This notebook (generated from the identical script `plot.py` by `build_notebook.py`)
#
# 1. identifies, among the several local copies of the chains in other `plots/` folders, the copy
#    that reproduces every paper number, and the original chain in a CoCoA install it came from;
# 2. reproduces the paper's raw $r$ values and FoMs to the printed digits;
# 3. recomputes every bias with the user's coverage-calibrated metric
#    $n=\sqrt2\,\mathrm{erf}^{-1}(1-e^{-r^2/2})$ (forward, reverse, and fiducial versions),
#    at burn-in 0.2 and 0.3;
# 4. cross-checks a subset with plain NumPy on the raw chain files;
# 5. adds robustness diagnostics: leave-one-chain-file-out ranges of every bias, an empirical
#    (non-Gaussian) coverage version of each bias, and a burn-in trace (0.1-0.5) for the flagged cases.
#
# The chains are read in place from the other folders (`../<folder>/data/...`) and never modified:
# getdist's pickle cache is pointed at this folder's gitignored `data/.getdist_cache/` (never the default
# `~/.cache/getdist_cache/`, and never `no_cache=True`, which in getdist 1.6.2 deletes an existing pickle of
# the same name in the cache directory). Nothing is copied.

# %%
import os
import sys
import json
import glob
import time
import platform
import itertools
from multiprocessing import Pool

import numpy as np
import scipy
from scipy.special import erfinv
import yaml

IN_NOTEBOOK = 'ipykernel' in sys.modules
import matplotlib
if not IN_NOTEBOOK:
    matplotlib.use('Agg')

import getdist
from getdist import loadMCSamples

# OUTDIR = the folder that contains plot.py / plot.ipynb (the notebook is executed with that folder
# as its working directory), so the folder can be moved without editing the code.
OUTDIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
if not os.path.isfile(os.path.join(OUTDIR, 'plot.py')):
    raise RuntimeError('run plot.py / plot.ipynb from its own folder; OUTDIR = ' + OUTDIR)
PLOTS = os.path.dirname(OUTDIR)          # the plots/ repo root; chain copies live in sibling folders
# plot.py writes the deliverables into OUTDIR; the executed notebook writes its own copies into
# OUTDIR/notebook_run so that the two runs can be compared number by number.
RUNDIR = os.path.join(OUTDIR, 'notebook_run') if IN_NOTEBOOK else OUTDIR
os.makedirs(RUNDIR, exist_ok=True)
NPROC = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))

# the scenario -> copy folders / original folders table is shared with make_sources.py
sys.dont_write_bytecode = True
sys.path.insert(0, OUTDIR)
import make_sources as MS

RUN_INFO = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                matplotlib=matplotlib.__version__, getdist=getdist.__version__,
                executable=sys.executable, host=platform.node(),
                mode='notebook' if IN_NOTEBOOK else 'script', nproc=NPROC,
                started=time.strftime('%Y-%m-%d %H:%M:%S'))
print(RUN_INFO)
T0 = time.time()

# %% [markdown]
# ## 1. Inputs and fixed conventions
#
# * **Chains.** 4 scenarios x 5 chains: `baseline`, `limber`, `noRSD`, `hmcode20`,
#   `limber_noRSD_hmcode20`. The *primary* copy of each scenario is the folder whose old notebook
#   printed the paper's numbers:
#
#   | scenario | paper name | primary copies (relative to `plots/`) |
#   |---|---|---|
#   | `roman_real` | Roman-Real | `contours_roman_real_lcdm/data/` |
#   | `roman_fourier` | Roman-Harmonic | `contours_roman_fourier_lcdm/data/` (May 2026 runs, not `legacy/`) |
#   | `lsst_real` | Rubin-Real | `contours_lsst_real_lcdm/data/` |
#   | `lsst_fourier` | Rubin-Harmonic | `contours_lsst_fourier_lcdm/data/` (May 2026 runs, not `legacy/`) |
#
#   Every other copy (in `contours_*_real_fourier_lcdm`, `FoM_all_lcdm`, `contours_all_lcdm`,
#   `legacy/` subfolders) is listed in `data/SOURCES` with its sha256 and grouped below into
#   distinct *versions*; every distinct version is analysed, so the choice can be checked.
# * **Fiducial** $(\Omega_\mathrm{m},\sigma_8)$ is read from the `1.txt` of the baseline evaluate run
#   of each project (the run that generated the data vector) and compared with the value hard-coded in
#   the old notebooks ($\Omega_\mathrm{m}=0.316$, $\sigma_8=0.81164266$).
# * **Burn-in**: getdist `ignore_rows` = 0.2 (the paper's setting: the first 20% of the rows of each
#   chain file are dropped), and 0.3 as a robustness check.
# * $S_8=\sigma_8(\Omega_\mathrm{m}/0.3)^{0.5}$, added with `addDerived`, then `updateBaseStatistics()`.
# * Means and covariances are weighted with the cobaya `weight` column and normalised by
#   $\sum w$ (getdist convention). Contours `[0.68, 0.95]` (only relevant for getdist settings).

# %%
SCENARIOS = ['roman_real', 'roman_fourier', 'lsst_real', 'lsst_fourier']
LABEL = {'roman_real': 'Roman-Real', 'roman_fourier': 'Roman-Harmonic',
         'lsst_real': 'Rubin-Real', 'lsst_fourier': 'Rubin-Harmonic'}
CHAINS = MS.CHAINS                                   # baseline first
APPROX = ['limber', 'noRSD', 'hmcode20', 'limber_noRSD_hmcode20']
APPROX_LABEL = {'limber': 'Limber', 'noRSD': 'noRSD', 'hmcode20': 'HMCode',
                'limber_noRSD_hmcode20': 'Limber+noRSD+HMCode'}
PRIMARY = {'roman_real': 'contours_roman_real_lcdm/data',
           'roman_fourier': 'contours_roman_fourier_lcdm/data',
           'lsst_real': 'contours_lsst_real_lcdm/data',
           'lsst_fourier': 'contours_lsst_fourier_lcdm/data'}
EVALUATE = {'roman_real': MS.APX + '/roman_real/chains/roman_baseline_evaluate/1.txt',
            'roman_fourier': MS.APX + '/roman_fourier/chains/roman_baseline_evaluate/1.txt',
            'lsst_real': MS.CAS + '/lsst_real/chains/lsst_baseline_evaluate/1.txt',
            'lsst_fourier': MS.CAS + '/lsst_fourier/chains/lsst_baseline_evaluate/1.txt'}
NOTEBOOK_FID = {'omegam': 0.316, 'sigma8': 0.81164266}
BURNINS = [0.2, 0.3]
IB0 = 0.2                                            # the paper's burn-in

# Paper values (main.tex @ 491e77d), raw Mahalanobis r with the baseline covariance, ignore_rows 0.2
PAPER_BIAS = {'roman_real': [0.73, 0.70, 0.61, 0.96], 'roman_fourier': [0.75, 0.75, 0.56, 1.12],
              'lsst_real': [1.79, 2.05, 0.98, 2.76], 'lsst_fourier': [1.97, 2.31, 1.24, 3.12]}
PAPER_FID = {'roman_real': 0.25, 'roman_fourier': 0.18, 'lsst_real': 0.07, 'lsst_fourier': 0.11}
PAPER_FOM = {'roman_real': 2.9e4, 'roman_fourier': 3.7e4, 'lsst_real': 9.3e4, 'lsst_fourier': 1.1e5}
PAPER_LINES = {'bias': 'main.tex:584-589', 'fid': 'main.tex:620', 'fom': 'main.tex:636'}


def key(ib):
    return f'{ib:.1f}'


# %% [markdown]
# ## 2. Local copies, versions and source check
#
# `data/SOURCES` (written by `make_sources.py` in a Slurm job) lists every file of every local copy
# with sha256, size and mtime, and the byte-identical original file in an install. Here we
#
# * stop if any listed copy (or existing original) changed size or mtime since `SOURCES` was written
#   (the job additionally re-hashes everything at the end);
# * group the copies of each (scenario, chain) into *versions* = identical sets of chain `.txt` files,
#   and name each version after its original folder.

# %%
rows = [l.rstrip('\n').split('\t') for l in open(os.path.join(OUTDIR, 'data', 'SOURCES'))
        if not l.startswith('#')]
hdr, rows = rows[0], rows[1:]
src = [dict(zip(hdr, r)) for r in rows]
changed, missing_orig = [], []
for r in src:
    if r['copy_dir'] != '-':
        p = os.path.join(PLOTS, r['copy_dir'], r['file'])
        sz, mt = MS.stat(p)
        if str(sz) != r['size'] or mt != r['mtime']:
            changed.append(p)
    if r['orig_path'] != '-':
        if os.path.exists(r['orig_path']):
            sz, mt = MS.stat(r['orig_path'])
            if str(sz) != r['orig_size'] or mt != r['orig_mtime']:
                changed.append(r['orig_path'])
        else:
            missing_orig.append(r['orig_path'])
if changed:
    raise RuntimeError('files changed since data/SOURCES was written (decide before refreshing):\n'
                       + '\n'.join(changed))
print(f'source check: {len(src)} SOURCES lines, no size/mtime change; missing originals: {len(missing_orig)}')


def scen_chain_of(copy_dir):
    folder, name = os.path.dirname(copy_dir), os.path.basename(copy_dir)
    for s, (prefix, cfolders, _) in MS.SCEN.items():
        if folder in cfolders:
            c = name[len(prefix + '_lcdm_'):].split('_mcmc')[0]
            return s, c
    raise RuntimeError('unknown copy folder ' + copy_dir)


copies = {}
for r in src:
    if r['copy_dir'] == '-':
        continue
    d = copies.setdefault(r['copy_dir'], dict(txt={}, other={}))
    (d['txt'] if r['file'].endswith('.txt') else d['other'])[r['file']] = r
orig_txt = {}                      # original folder -> {file: sha}
for r in src:
    if r['orig_path'] != '-' and r['file'].endswith('.txt'):
        orig_txt.setdefault(os.path.dirname(r['orig_path']), {})[r['file']] = r['orig_sha256']
for od in orig_txt:                # make sure the full .txt set of each original is known
    for p in glob.glob(od + '/*.txt'):
        orig_txt[od].setdefault(os.path.basename(p), None)

VERS = {s: {c: {} for c in CHAINS} for s in SCENARIOS}     # scen -> chain -> version name -> info
for cd in sorted(copies):
    s, c = scen_chain_of(cd)
    txt = copies[cd]['txt']
    sig = tuple((f, txt[f]['sha256']) for f in sorted(txt))
    origs = sorted(set(os.path.dirname(txt[f]['orig_path']) for f in txt
                       if txt[f]['match'].startswith('identical')))
    if (len(origs) == 1 and all(txt[f]['match'].startswith('identical') for f in txt)
            and set(orig_txt[origs[0]]) == set(txt)):
        vname = origs[0]
    else:
        vname = 'unmatched:' + MS.hashlib.sha256(repr(sig).encode()).hexdigest()[:10]
    v = VERS[s][c].setdefault(vname, dict(sig=sig, copies=[], original=vname if not vname.startswith('unmatched')
                                          else None, n_files=len(txt),
                                          bytes=sum(int(txt[f]['size']) for f in txt)))
    if v['sig'] != sig:
        raise RuntimeError('two different file sets map to ' + vname)
    v['copies'].append(cd)
for s in SCENARIOS:
    for c in CHAINS:
        prim = f"{PRIMARY[s]}/{MS.SCEN[s][0]}_lcdm_{c}_mcmc"
        for vname, v in VERS[s][c].items():
            v['primary'] = prim in v['copies']
            v['rep'] = prim if v['primary'] else sorted(v['copies'])[0]
        if sum(v['primary'] for v in VERS[s][c].values()) != 1:
            raise RuntimeError(f'primary copy {prim} not found exactly once')

for s in SCENARIOS:
    print(f'== {LABEL[s]}')
    for c in CHAINS:
        for vname, v in VERS[s][c].items():
            tag = 'PRIMARY' if v['primary'] else '       '
            print(f'  {tag} {c:22s} {v["n_files"]} files {v["bytes"] / 1e6:7.0f} MB  orig={vname}')
            for cd in sorted(v['copies']):
                print(f'            copy: {cd}')

# %% [markdown]
# ## 3. Fiducial cosmology
#
# Read $\Omega_\mathrm{m}$ and the derived $\sigma_8$ from each project's baseline evaluate run, and
# compare with the old notebooks' hard-coded values.

# %%
FID = {}
for s in SCENARIOS:
    lines = open(EVALUATE[s]).read().split('\n')
    h = lines[0].lstrip('#').split()
    vals = dict(zip(h, map(float, lines[1].split())))
    f = {'omegam': vals['omegam'], 'sigma8': vals['sigma8']}
    f['S8'] = f['sigma8'] * (f['omegam'] / 0.3) ** 0.5
    FID[s] = dict(source=EVALUATE[s], **f,
                  inputs={k: vals[k] for k in ['As_1e9', 'ns', 'H0', 'omegab', 'mnu', 'w'] if k in vals},
                  equals_notebook=bool(f['omegam'] == NOTEBOOK_FID['omegam']
                                       and f['sigma8'] == NOTEBOOK_FID['sigma8']))
    print(f"{LABEL[s]:15s} omegam={f['omegam']} sigma8={f['sigma8']} S8={f['S8']:.8f} "
          f"equals notebook value: {FID[s]['equals_notebook']}")
if not all(FID[s]['equals_notebook'] for s in SCENARIOS):
    raise RuntimeError('fiducial differs from the notebooks; check before using')

# %% [markdown]
# ## 4. Do the compared chains differ only in the intended setting?
#
# Flattened `input.yaml` of each primary approximation chain vs the primary baseline of the same
# scenario (the `covmat` key only sets the initial proposal and does not change the posterior).

# %%
def flat(d, pre=''):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f'{pre}{k}.'))
    else:
        out[pre[:-1]] = d
    return out


YAMLDIFF = {}
for s in SCENARIOS:
    pv = {c: [v for v in VERS[s][c].values() if v['primary']][0] for c in CHAINS}
    yb = flat(yaml.safe_load(open(os.path.join(PLOTS, pv['baseline']['rep'], 'input.yaml'))))
    YAMLDIFF[s] = {}
    for c in APPROX:
        ya = flat(yaml.safe_load(open(os.path.join(PLOTS, pv[c]['rep'], 'input.yaml'))))
        diff = {k: [str(yb.get(k)), str(ya.get(k))] for k in sorted(set(yb) | set(ya))
                if yb.get(k) != ya.get(k) and not k.startswith('output')}
        YAMLDIFF[s][c] = diff
        print(f'{LABEL[s]:15s} {c:22s}', {k.split('.')[-1]: v for k, v in diff.items()})

# %% [markdown]
# ## 5. Load every distinct chain version with getdist
#
# One getdist load per (version, burn-in), in parallel worker processes. Each worker returns only
# summary numbers: means of $(\Omega_\mathrm{m},\sigma_8,S_8)$, the weighted covariances in
# $(\Omega_\mathrm{m},S_8)$ and $(\Omega_\mathrm{m},\sigma_8)$, the FoM, the FoM of each chain file
# separately (the post-burn-in rows of `1.txt`, `2.txt`, ... using getdist's stored chain offsets),
# and a Gaussianity check (the weighted fraction of samples inside the chain's own 1- and 2-"sigma"
# Mahalanobis ellipses, $d^2<2.2958$ and $d^2<6.1801$, which is 0.6827 / 0.9545 for a Gaussian).
#
# FoM $=1/\sqrt{\det \mathrm{Cov}}$, computed exactly like the old notebooks
# (`getCov(pars=[i, j])`); the bias metric uses `cov(pars=[i, j])` like the old notebooks.

# %%
R2_1SIG = -2 * np.log1p(-0.6826894921370859)      # 2.2958 : 2D Mahalanobis radius^2 enclosing 68.27%
R2_2SIG = -2 * np.log1p(-0.9544997361036416)      # 6.1801 : ... enclosing 95.45%


def fom(cov):
    det = np.linalg.det(cov)
    return float(1.0 / np.sqrt(det)) if (det > 0 and np.isfinite(det)) else float('nan')


def count_rows(path):
    n = 0
    with open(path, 'rb') as f:
        for line in f:
            if line.strip() and not line.startswith(b'#'):
                n += 1
    return n


def chain_stats(task):
    rel, ib, keep_d2 = task
    path = os.path.join(PLOTS, rel)
    cache = os.path.join(OUTDIR, 'data', '.getdist_cache', f'getdist-{getdist.__version__}_ignore{ib}')
    assert os.path.realpath(cache).startswith(os.path.realpath(os.path.join(OUTDIR, 'data')) + os.sep)
    getdist.cache_dir = cache          # loadMCSamples reads/writes its pickle here (per worker process)
    s = loadMCSamples(path + '/', settings={'ignore_rows': ib, 'contours': [0.68, 0.95]})
    p = s.getParams()
    s.addDerived(p.sigma8 * (p.omegam / 0.3) ** 0.5, 'S8', label=r'S_8')
    s.updateBaseStatistics()          # getdist 1.6.2: index is stale after addDerived otherwise
    io, isg, i8 = s.index['omegam'], s.index['sigma8'], s.index['S8']
    if not np.array_equal(s.samples[:, i8], s.samples[:, isg] * (s.samples[:, io] / 0.3) ** 0.5):
        raise RuntimeError('S8 column mismatch ' + rel)
    if not (np.all(np.isfinite(s.samples[:, [io, isg, i8]])) and np.all(np.isfinite(s.weights))):
        raise RuntimeError('non-finite samples/weights ' + rel)
    m = s.getMeans()
    C_os = s.cov(pars=[io, i8])
    C_osig = s.cov(pars=[io, isg])
    files = sorted(glob.glob(path + '/*.txt'), key=lambda x: int(os.path.basename(x)[:-4]))
    offs = np.asarray(s.chain_offsets)
    if len(offs) != len(files) + 1:
        raise RuntimeError(f'{rel}: {len(offs) - 1} chain segments for {len(files)} files')
    per, moments = [], []
    shift = np.array([m[io], m[i8]])
    for k, (a, b) in enumerate(zip(offs[:-1], offs[1:])):
        w = s.weights[a:b]
        x = s.samples[a:b][:, [io, i8]]
        xs = x - shift                  # per-file weighted moments about the combined mean (for leave-one-out)
        moments.append(dict(file=os.path.basename(files[k]), W=float(w.sum()), Sx=(w @ xs).tolist(),
                            Sxx=((xs.T * w) @ xs).tolist(), shift=shift.tolist(),
                            mean=(shift + (w @ xs) / w.sum()).tolist()))
        y = s.samples[a:b][:, [io, isg]]
        mu = w @ x / w.sum()
        Cx = ((x - mu).T * w) @ (x - mu) / w.sum()
        muy = w @ y / w.sum()
        Cy = ((y - muy).T * w) @ (y - muy) / w.sum()
        per.append(dict(file=os.path.basename(files[k]), rows_kept=int(b - a), weight_sum=float(w.sum()),
                        fom_om_S8=fom(Cx), fom_om_sigma8=fom(Cy)))
    # Gaussianity / coverage check of the 2D (omegam, S8) posterior
    x = s.samples[:, [io, i8]] - np.array([m[io], m[i8]])
    d2 = np.einsum('ij,jk,ik->i', x, np.linalg.inv(C_os), x)
    w = s.weights
    cover1 = float(w[d2 < R2_1SIG].sum() / w.sum())
    cover2 = float(w[d2 < R2_2SIG].sum() / w.sum())
    # weighted marginal skewness
    skew = {}
    for nm, i in (('omegam', io), ('S8', i8)):
        dv = s.samples[:, i] - m[i]
        skew[nm] = float((w @ dv ** 3) / w.sum() / ((w @ dv ** 2) / w.sum()) ** 1.5)
    out = dict(path=rel, ignore_rows=ib, n_files=len(files), rows_kept=int(s.numrows),
               weight_sum=float(s.norm),
               mean={'omegam': float(m[io]), 'sigma8': float(m[isg]), 'S8': float(m[i8])},
               cov_om_S8=C_os.tolist(), cov_om_sigma8=C_osig.tolist(),
               fom_om_S8=fom(s.getCov(pars=[io, i8])), fom_om_sigma8=fom(s.getCov(pars=[io, isg])),
               per_file=per, gauss_cover_1sig=cover1, gauss_cover_2sig=cover2, skewness=skew)
    for key_, pair in (('om_S8', 'fom_om_S8'), ('om_sigma8', 'fom_om_sigma8')):
        f = [q[pair] for q in per]
        out[f'per_file_spread_{key_}'] = float((max(f) - min(f)) / out[pair])
    out['per_file_moments'] = moments
    if keep_d2:                          # reference chains: keep d^2 (own mean, own C) for the empirical coverage
        out['_d2'], out['_w'] = d2, np.array(w)
    if ib == IB0:
        out['rows_raw'] = [count_rows(fn) for fn in files]
    return out


# extra burn-ins for the burn-in trace (section 8d): primary versions only
TRACE_IB = [0.1, 0.2, 0.3, 0.4, 0.5]
TRACE = {'lsst_real': CHAINS, 'roman_real': ['baseline', 'limber_noRSD_hmcode20']}
tasks = []
for s in SCENARIOS:
    for c in CHAINS:
        for vname, v in VERS[s][c].items():
            ibs = list(BURNINS)
            if v['primary'] and c in TRACE.get(s, []):
                ibs += [ib for ib in TRACE_IB if ib not in BURNINS]
            for ib in ibs:
                tasks.append((v['rep'], ib, c == 'baseline'))
print(f'{len(tasks)} getdist loads on {NPROC} processes')
t1 = time.time()
with Pool(NPROC) as pool:
    out = pool.map(chain_stats, tasks, chunksize=1)
STATS = {(o['path'], key(o['ignore_rows'])): o for o in out}
print(f'loaded in {time.time() - t1:.0f} s')


def st(s, c, ib, vname=None):
    """Summary of chain c of scenario s (primary version unless vname is given)."""
    if vname is None:
        vname = [n for n, v in VERS[s][c].items() if v['primary']][0]
    return STATS[(VERS[s][c][vname]['rep'], key(ib))]


# %% [markdown]
# ## 6. Metrics
#
# For a test mean $\mu_t$, a reference mean $\mu_\mathrm{ref}$ and the reference covariance
# $C_\mathrm{ref}$ in $(\Omega_\mathrm{m},S_8)$:
#
# $$r^2=\Delta\mu^T C_\mathrm{ref}^{-1}\Delta\mu,\qquad P=1-e^{-r^2/2},\qquad n=\sqrt2\,\mathrm{erf}^{-1}(P).$$
#
# * $r$ (labelled *old r, outdated, not coverage-calibrated*) is what the paper quotes.
# * $n$ is the coverage-calibrated significance: for a Gaussian 2D posterior, $P$ is the probability
#   mass inside the reference ellipse that passes through the test mean, and $n$ is the 1D number of
#   sigma with the same two-sided mass. $n=1$: the test mean is on the 68.27% contour.
# * *forward*: reference = baseline ($C_\mathrm{base}$), the paper's direction;
#   *reverse*: reference = the approximation chain ($C_\mathrm{test}$);
#   *fiducial*: test point = fiducial, reference = each chain (its own mean and covariance).
#   For the baseline, the fiducial value is the paper's "Baseline mean vs fiducial".

# %%
def r_of(dmu, C):
    dmu = np.asarray(dmu, float)
    return float(np.sqrt(max(float(dmu @ np.linalg.inv(np.asarray(C)) @ dmu), 0.0)))


def n_of(r):
    return float(np.sqrt(2.0) * erfinv(-np.expm1(-r * r / 2.0)))


CHECKS = {'r2=1': n_of(1.0), 'r2=2.2958': n_of(np.sqrt(2.2958)), 'r2=R2_1SIG': n_of(np.sqrt(R2_1SIG)),
          'r2=R2_2SIG': n_of(np.sqrt(R2_2SIG))}
print('check values:', CHECKS)
assert abs(CHECKS['r2=1'] - 0.515) < 5e-4 and abs(CHECKS['r2=2.2958'] - 1.0) < 5e-4
assert abs(CHECKS['r2=R2_1SIG'] - 1.0) < 1e-9 and abs(CHECKS['r2=R2_2SIG'] - 2.0) < 1e-9


def mu2(o):
    return np.array([o['mean']['omegam'], o['mean']['S8']])


def bias_block(b, t):
    """forward (C_base), reverse (C_test) r and n between baseline summary b and test summary t."""
    d = mu2(t) - mu2(b)
    rf, rr = r_of(d, b['cov_om_S8']), r_of(d, t['cov_om_S8'])
    return dict(dmu=d.tolist(), r_old=rf, n_fwd=n_of(rf), r_rev=rr, n_rev=n_of(rr))


def fid_block(s, o):
    d = np.array([FID[s]['omegam'], FID[s]['S8']]) - mu2(o)
    r = r_of(d, o['cov_om_S8'])
    return dict(dmu=d.tolist(), r=r, n=n_of(r))


BIAS, FIDB, CH = {}, {}, {}
for s in SCENARIOS:
    BIAS[s], FIDB[s], CH[s] = {}, {}, {}
    for c in CHAINS:
        CH[s][c], FIDB[s][c] = {}, {}
        for ib in BURNINS:
            o = st(s, c, ib)
            CH[s][c][key(ib)] = {k: o[k] for k in ['path', 'n_files', 'rows_kept', 'weight_sum', 'mean',
                                                   'cov_om_S8', 'cov_om_sigma8', 'fom_om_S8', 'fom_om_sigma8',
                                                   'per_file', 'per_file_spread_om_S8',
                                                   'per_file_spread_om_sigma8', 'gauss_cover_1sig',
                                                   'gauss_cover_2sig', 'skewness']}
            CH[s][c][key(ib)]['dfom_om_S8_pct_vs_baseline'] = 100 * (o['fom_om_S8'] / st(s, 'baseline', ib)['fom_om_S8'] - 1)
            FIDB[s][c][key(ib)] = fid_block(s, o)
    for c in APPROX:
        BIAS[s][c] = {key(ib): bias_block(st(s, 'baseline', ib), st(s, c, ib)) for ib in BURNINS}

# %% [markdown]
# ## 7. Reproduce the paper (old raw r, burn-in 0.2, primary copies)

# %%
def f2(x):
    return f'{x:.2f}'


def sig2(x):
    return float(f'{x:.2g}')


PAPER_SYNC = []
for s in SCENARIOS:
    for c, pv in zip(APPROX, PAPER_BIAS[s]):
        b = BIAS[s][c][key(IB0)]
        PAPER_SYNC.append(dict(quantity=f'bias {APPROX_LABEL[c]}', scenario=LABEL[s], where=PAPER_LINES['bias'],
                               paper=pv, r_old=b['r_old'], r_old_2dp=f2(b['r_old']),
                               match=f2(b['r_old']) == f2(pv), n_fwd=b['n_fwd'], n_rev=b['n_rev']))
    fb = FIDB[s]['baseline'][key(IB0)]
    PAPER_SYNC.append(dict(quantity='Baseline mean vs fiducial', scenario=LABEL[s], where=PAPER_LINES['fid'],
                           paper=PAPER_FID[s], r_old=fb['r'], r_old_2dp=f2(fb['r']),
                           match=f2(fb['r']) == f2(PAPER_FID[s]), n_fwd=fb['n'], n_rev=None))
    fo = st(s, 'baseline', IB0)
    PAPER_SYNC.append(dict(quantity='Baseline FoM(Om,S8)', scenario=LABEL[s], where=PAPER_LINES['fom'],
                           paper=PAPER_FOM[s], fom=fo['fom_om_S8'], fom_2sig=sig2(fo['fom_om_S8']),
                           match=sig2(fo['fom_om_S8']) == PAPER_FOM[s],
                           per_file_spread=fo['per_file_spread_om_S8']))
print(f"{'scenario':15s} {'quantity':32s} {'paper':>8s} {'repro':>10s} match {'n_fwd':>6s} {'n_rev':>6s}")
for p in PAPER_SYNC:
    if 'fom' in p:
        print(f"{p['scenario']:15s} {p['quantity']:32s} {p['paper']:8.2g} {p['fom']:10.1f} {str(p['match']):5s}")
    else:
        nr = '' if p['n_rev'] is None else f"{p['n_rev']:6.3f}"
        print(f"{p['scenario']:15s} {p['quantity']:32s} {p['paper']:8.2f} {p['r_old']:10.5f} {str(p['match']):5s} "
              f"{p['n_fwd']:6.3f} {nr}")
N_MATCH = sum(p['match'] for p in PAPER_SYNC)
print(f'{N_MATCH}/{len(PAPER_SYNC)} paper numbers reproduced')

# %% [markdown]
# ### 7b. Which FoM setting reproduces the paper?
#
# FoM of the primary baseline for burn-in 0.2/0.3 and the parameter pairs $(\Omega_\mathrm{m},S_8)$ /
# $(\Omega_\mathrm{m},\sigma_8)$, and for every other baseline version, rounded to the paper's two
# significant digits.

# %%
FOM_SEARCH = {}
for s in SCENARIOS:
    FOM_SEARCH[s] = []
    for vname, v in VERS[s]['baseline'].items():
        for ib in BURNINS:
            o = st(s, 'baseline', ib, vname)
            for pair in ('om_S8', 'om_sigma8'):
                x = o['fom_' + pair]
                FOM_SEARCH[s].append(dict(version=vname, primary=v['primary'], ignore_rows=ib, pair=pair,
                                          fom=x, fom_2sig=sig2(x), matches_paper=sig2(x) == PAPER_FOM[s]))
    print(f'== {LABEL[s]} paper {PAPER_FOM[s]:.2g}')
    for e in FOM_SEARCH[s]:
        print(f"   {'PRIMARY' if e['primary'] else '       '} ib={e['ignore_rows']} {e['pair']:10s} "
              f"{e['fom']:10.1f} -> {e['fom_2sig']:.2g} {'MATCH' if e['matches_paper'] else ''}  {e['version']}")

# %% [markdown]
# ### 7c. Old raw r for every combination of chain versions (burn-in 0.2)
#
# Where a scenario has more than one version of a chain (the Feb-2026 `legacy` harmonic runs and the
# May-2026 reruns), every (baseline version, approximation version) pair is evaluated, to show which
# copies reproduce the paper.

# %%
CANDIDATES = {}
for s in SCENARIOS:
    CANDIDATES[s] = []
    for bname in VERS[s]['baseline']:
        b = st(s, 'baseline', IB0, bname)
        fb = fid_block(s, b)
        CANDIDATES[s].append(dict(quantity='Baseline mean vs fiducial', baseline_version=bname, test_version=None,
                                  r_old=fb['r'], r_old_2dp=f2(fb['r']), paper=PAPER_FID[s],
                                  match=f2(fb['r']) == f2(PAPER_FID[s])))
        for c, pv in zip(APPROX, PAPER_BIAS[s]):
            for tname in VERS[s][c]:
                bb = bias_block(b, st(s, c, IB0, tname))
                CANDIDATES[s].append(dict(quantity=f'bias {APPROX_LABEL[c]}', baseline_version=bname,
                                          test_version=tname, r_old=bb['r_old'], r_old_2dp=f2(bb['r_old']),
                                          paper=pv, match=f2(bb['r_old']) == f2(pv)))
    if any(len(VERS[s][c]) > 1 for c in CHAINS):
        print(f'== {LABEL[s]}')
        for e in CANDIDATES[s]:
            print(f"   {e['quantity']:30s} r={e['r_old']:.4f} paper={e['paper']:.2f} {'MATCH' if e['match'] else '     '}"
                  f"  base={os.path.basename(e['baseline_version'])}  test={os.path.basename(e['test_version'] or '-')}")

# %% [markdown]
# ### 7d. The "Fiducial 0.107" printed by `contours_roman_real_fourier_lcdm/plot.ipynb`
#
# That notebook loops over all 10 chains (5 real + 5 harmonic), always with the **real-space** baseline
# mean and covariance as reference, and prints them with a label list of only 7 entries
# (5 setup names + `'Fiducial'` appended twice by the plotting cell), so `zip` truncates. The lines
# labelled "Fiducial" are therefore the harmonic Baseline, Limber and noRSD means vs the real-space
# Baseline mean, with $C_\mathrm{base}^\mathrm{real}$. Recomputed here:

# %%
NB0107 = {}
rb = st('roman_real', 'baseline', IB0)
for c, printed in (('baseline', 0.107), ('limber', 0.733), ('noRSD', 0.729)):
    r = r_of(mu2(st('roman_fourier', c, IB0)) - mu2(rb), rb['cov_om_S8'])
    NB0107[c] = dict(printed=printed, r=r, match=f'{r:.3f}' == f'{printed:.3f}')
    print(f'Roman-Harmonic {c:9s} mean vs Roman-Real Baseline mean, C_real_base: r = {r:.4f} '
          f'(notebook printed {printed}) match={NB0107[c]["match"]}')

# %% [markdown]
# ## 8. Coverage-calibrated results
#
# Burn-in 0.2 (paper) and 0.3. Flags: `|dn|>0.05` between the two burn-ins (forward, reverse, fiducial),
# and `|dFoM| > half the per-file spread` ((max-min) of the per-file FoMs at burn-in 0.2).

# %%
FLAGS = []
for s in SCENARIOS:
    for c in APPROX:
        for q in ('n_fwd', 'n_rev'):
            d = BIAS[s][c]['0.3'][q] - BIAS[s][c]['0.2'][q]
            if abs(d) > 0.05:
                FLAGS.append(dict(scenario=s, chain=c, quantity=q, delta=d))
    for c in CHAINS:
        d = FIDB[s][c]['0.3']['n'] - FIDB[s][c]['0.2']['n']
        if abs(d) > 0.05:
            FLAGS.append(dict(scenario=s, chain=c, quantity='n_fid', delta=d))
        for pair in ('om_S8', 'om_sigma8'):
            a, b = CH[s][c]['0.2'], CH[s][c]['0.3']
            per = [q['fom_' + pair] for q in a['per_file']]
            half = 0.5 * (max(per) - min(per))
            d = b['fom_' + pair] - a['fom_' + pair]
            if abs(d) > half:
                FLAGS.append(dict(scenario=s, chain=c, quantity='fom_' + pair, delta=d, half_spread=half))
print(f'{len(FLAGS)} burn-in flags')
for f in FLAGS:
    print('  FLAG', f)

for s in SCENARIOS:
    print(f'== {LABEL[s]}')
    print(f"   {'approximation':22s} {'ib':>3s} {'old r':>7s} {'n fwd':>7s} {'n rev':>7s}")
    for c in APPROX:
        for ib in BURNINS:
            b = BIAS[s][c][key(ib)]
            print(f"   {APPROX_LABEL[c]:22s} {ib:3.1f} {b['r_old']:7.4f} {b['n_fwd']:7.4f} {b['n_rev']:7.4f}")
    print(f"   {'chain':22s} {'ib':>3s} {'fid r':>7s} {'fid n':>7s} {'FoM(Om,S8)':>11s} {'FoM(Om,s8)':>11s} "
          f"{'spread':>7s} {'dFoM%':>7s} {'cov68':>6s} {'cov95':>6s}")
    for c in CHAINS:
        for ib in BURNINS:
            o, fb = CH[s][c][key(ib)], FIDB[s][c][key(ib)]
            print(f"   {c:22s} {ib:3.1f} {fb['r']:7.4f} {fb['n']:7.4f} {o['fom_om_S8']:11.1f} {o['fom_om_sigma8']:11.1f} "
                  f"{o['per_file_spread_om_S8']:7.3f} {o['dfom_om_S8_pct_vs_baseline']:7.2f} "
                  f"{o['gauss_cover_1sig']:6.3f} {o['gauss_cover_2sig']:6.3f}")

# %% [markdown]
# ### 8b. Leave-one-chain-file-out range of every bias
#
# Analogous to the per-file FoM spread: each bias is recomputed with one chain file removed
# (after burn-in), once for every file of the reference (baseline) chain and separately for every file of
# the test chain. The mean and covariance of the remaining files are combined exactly from per-file
# weighted moments. The reported range is [min, max] of $n$ over the dropped files. Fiducial biases:
# drop each file of the chain itself.

# %%
def combine(moms, idx):
    """Weighted mean and covariance of the files idx from their moments about a common shift."""
    W = sum(moms[k]['W'] for k in idx)
    Sx = sum(np.array(moms[k]['Sx']) for k in idx)
    Sxx = sum(np.array(moms[k]['Sxx']) for k in idx)
    a = Sx / W
    return np.array(moms[0]['shift']) + a, Sxx / W - np.outer(a, a)


# sanity: all files together reproduce the getdist mean and covariance
for (rel, kib), o in STATS.items():
    mu_c, C_c = combine(o['per_file_moments'], range(len(o['per_file_moments'])))
    assert np.allclose(mu_c, mu2(o), rtol=0, atol=1e-12) and np.allclose(C_c, o['cov_om_S8'], rtol=1e-9, atol=0), rel


def loo_bias(b, t):
    """n with one file of the baseline b (or of the test t) dropped; forward metric (C_base)."""
    Mb, Mt = b['per_file_moments'], t['per_file_moments']
    mt, mb, Cb = mu2(t), mu2(b), np.array(b['cov_om_S8'])
    drop_b, drop_t = [], []
    for k in range(len(Mb)):
        m_k, C_k = combine(Mb, [j for j in range(len(Mb)) if j != k])
        drop_b.append(n_of(r_of(mt - m_k, C_k)))
    for k in range(len(Mt)):
        m_k, _ = combine(Mt, [j for j in range(len(Mt)) if j != k])
        drop_t.append(n_of(r_of(m_k - mb, Cb)))
    return dict(n_drop_baseline_file=drop_b, n_drop_test_file=drop_t,
                range_drop_baseline=[min(drop_b), max(drop_b)], range_drop_test=[min(drop_t), max(drop_t)],
                range_all=[min(drop_b + drop_t), max(drop_b + drop_t)])


def loo_fid(s, o):
    M = o['per_file_moments']
    f = np.array([FID[s]['omegam'], FID[s]['S8']])
    d = []
    for k in range(len(M)):
        m_k, C_k = combine(M, [j for j in range(len(M)) if j != k])
        d.append(n_of(r_of(f - m_k, C_k)))
    return dict(n_drop_file=d, range=[min(d), max(d)])


LOO = {}
for s in SCENARIOS:
    LOO[s] = {'bias': {}, 'fiducial': {}}
    for c in APPROX:
        LOO[s]['bias'][c] = {key(ib): loo_bias(st(s, 'baseline', ib), st(s, c, ib)) for ib in BURNINS}
    for c in CHAINS:
        LOO[s]['fiducial'][c] = {key(ib): loo_fid(s, st(s, c, ib)) for ib in BURNINS}
    print(f'== {LABEL[s]}  leave-one-file-out n range (ignore_rows 0.2)')
    for c in APPROX:
        e, n0 = LOO[s]['bias'][c]['0.2'], BIAS[s][c]['0.2']['n_fwd']
        print(f"   {APPROX_LABEL[c]:22s} n={n0:.3f}  drop baseline file [{e['range_drop_baseline'][0]:.3f}, "
              f"{e['range_drop_baseline'][1]:.3f}]  drop test file [{e['range_drop_test'][0]:.3f}, {e['range_drop_test'][1]:.3f}]")
    e = LOO[s]['fiducial']['baseline']['0.2']
    print(f"   {'fiducial vs baseline':22s} n={FIDB[s]['baseline']['0.2']['n']:.3f}  drop baseline file "
          f"[{e['range'][0]:.3f}, {e['range'][1]:.3f}]")

# %% [markdown]
# ### 8c. Empirical (non-Gaussian) coverage of each forward bias
#
# Diagnostic only; $n$ stays the headline. For a forward bias with distance $r$, $F$ = weighted fraction of
# the **baseline** samples whose Mahalanobis distance from the baseline mean (with $C_\mathrm{base}$) is
# below $r$, i.e. the actual posterior mass inside the ellipse through the test mean;
# $n_\mathrm{emp}=\sqrt2\,\mathrm{erf}^{-1}(F)$. For a Gaussian posterior $F = 1-e^{-r^2/2}$ and
# $n_\mathrm{emp}=n$. The same for the fiducial point vs the baseline.

# %%
def n_emp(b, r):
    F = float(b['_w'][b['_d2'] < r * r].sum() / b['_w'].sum())
    return dict(F=F, P_gauss=float(-np.expm1(-r * r / 2)),
                n_emp=float(np.sqrt(2.0) * erfinv(F)) if F < 1 else float('inf'))


NEMP = {}
for s in SCENARIOS:
    NEMP[s] = {'bias': {}, 'fiducial': {}}
    for ib in BURNINS:
        b = st(s, 'baseline', ib)
        for c in APPROX:
            e = n_emp(b, BIAS[s][c][key(ib)]['r_old'])
            e['n'] = BIAS[s][c][key(ib)]['n_fwd']
            NEMP[s]['bias'].setdefault(c, {})[key(ib)] = e
        e = n_emp(b, FIDB[s]['baseline'][key(ib)]['r'])
        e['n'] = FIDB[s]['baseline'][key(ib)]['n']
        NEMP[s]['fiducial'][key(ib)] = e
    print(f'== {LABEL[s]}  n (Gaussian) vs n_emp (baseline samples), ignore_rows 0.2')
    for c in APPROX:
        e = NEMP[s]['bias'][c]['0.2']
        print(f"   {APPROX_LABEL[c]:22s} n={e['n']:.3f}  n_emp={e['n_emp']:.3f}  (P={e['P_gauss']:.4f}, F={e['F']:.4f})")
    e = NEMP[s]['fiducial']['0.2']
    print(f"   {'fiducial vs baseline':22s} n={e['n']:.3f}  n_emp={e['n_emp']:.3f}  (P={e['P_gauss']:.4f}, F={e['F']:.4f})")

# %% [markdown]
# ### 8d. Burn-in trace for the flagged cases (Rubin-Real, Roman-Real Limber+noRSD+HMCode)
#
# For `ignore_rows` = 0.1 ... 0.5: the baseline combined mean, the bias $r$ and $n$ of each traced
# approximation, the combined mean and the mean of every chain file of every traced chain, all in units of
# the baseline marginal $\sigma$ at the same burn-in (relative to the baseline combined mean), the weight
# fraction of each file, and the bias with one **baseline** file dropped (which file drives a shift).
# Reported only; the burn-in convention (0.2) is not changed here.

# %%
TRACE_OUT = {}
for s, chains in TRACE.items():
    TRACE_OUT[s] = {}
    for ib in TRACE_IB:
        b = st(s, 'baseline', ib)
        mb = mu2(b)
        sig = np.sqrt(np.diag(b['cov_om_S8']))
        e = dict(baseline_mean=mb.tolist(), baseline_sigma=sig.tolist(), chains={})
        for c in chains:
            o = st(s, c, ib)
            M = o['per_file_moments']
            W = sum(q['W'] for q in M)
            ce = dict(mean_in_base_sigma=((mu2(o) - mb) / sig).tolist(),
                      file_mean_in_base_sigma={q['file']: ((np.array(q['mean']) - mb) / sig).tolist() for q in M},
                      file_weight_fraction={q['file']: q['W'] / W for q in M})
            if c != 'baseline':
                bb = bias_block(b, o)
                ce.update(r=bb['r_old'], n=bb['n_fwd'],
                          n_drop_baseline_file=dict(zip([q['file'] for q in b['per_file_moments']],
                                                        loo_bias(b, o)['n_drop_baseline_file'])))
            e['chains'][c] = ce
        TRACE_OUT[s][key(ib)] = e
    print(f'== {LABEL[s]} burn-in trace')
    for ib in TRACE_IB:
        e = TRACE_OUT[s][key(ib)]
        line = f"   ib={ib:.1f} base mean Om={e['baseline_mean'][0]:.5f} S8={e['baseline_mean'][1]:.5f}"
        for c in chains[1:]:
            line += f"  {APPROX_LABEL[c]} n={e['chains'][c]['n']:.3f}"
        print(line)
    for ib in (0.2, 0.3):
        e = TRACE_OUT[s][key(ib)]
        for c in chains:
            fm = e['chains'][c]['file_mean_in_base_sigma']
            print(f"   ib={ib:.1f} {c:22s} combined (dOm,dS8)/sig_base=({e['chains'][c]['mean_in_base_sigma'][0]:+.3f},"
                  f"{e['chains'][c]['mean_in_base_sigma'][1]:+.3f})  files: " +
                  ' '.join(f"{f}:({v[0]:+.2f},{v[1]:+.2f})" for f, v in fm.items()))

# %% [markdown]
# ## 9. Independent NumPy recomputation
#
# For each scenario, the baseline and the `Limber+noRSD+HMCode` chains of the primary version are read
# with `np.loadtxt` (columns `weight`, `omegam`, `sigma8` by header name), the first
# `round(0.2 * nrows)` rows of each file are dropped (getdist's rule), and the weighted mean, covariance
# (normalised by $\sum w$), FoM, old $r$, $n$ and the fiducial $r$ are recomputed and compared with getdist.

# %%
def numpy_stats(rel, ib=IB0):
    path = os.path.join(PLOTS, rel)
    files = sorted(glob.glob(path + '/*.txt'), key=lambda x: int(os.path.basename(x)[:-4]))
    W, X = [], []
    for fn in files:
        with open(fn) as fh:
            h = fh.readline().lstrip('#').split()
        cols = [h.index('weight'), h.index('omegam'), h.index('sigma8')]
        a = np.loadtxt(fn, usecols=cols, ndmin=2)
        a = a[int(round(a.shape[0] * ib)):]
        W.append(a[:, 0])
        X.append(np.c_[a[:, 1], a[:, 2] * (a[:, 1] / 0.3) ** 0.5])
    w, x = np.concatenate(W), np.concatenate(X)
    mu = (w[:, None] * x).sum(0) / w.sum()
    d = x - mu
    C = (w[:, None] * d).T @ d / w.sum()
    return dict(rows_kept=int(len(w)), mean=mu.tolist(), cov=C.tolist(), fom=float(1 / np.sqrt(np.linalg.det(C))))


def numpy_task(t):
    return numpy_stats(t)


ntasks = []
for s in SCENARIOS:
    for c in ('baseline', 'limber_noRSD_hmcode20'):
        ntasks.append(st(s, c, IB0)['path'])
with Pool(NPROC) as pool:
    nout = dict(zip(ntasks, pool.map(numpy_task, ntasks, chunksize=1)))

NUMPY_CHECK = {}
maxrel = 0.0
for s in SCENARIOS:
    gb, gt = st(s, 'baseline', IB0), st(s, 'limber_noRSD_hmcode20', IB0)
    nb, nt = nout[gb['path']], nout[gt['path']]
    d = np.array(nt['mean']) - np.array(nb['mean'])
    r_np = r_of(d, nb['cov'])
    rf_np = r_of(np.array([FID[s]['omegam'], FID[s]['S8']]) - np.array(nb['mean']), nb['cov'])
    e = dict(rows_kept_baseline=[nb['rows_kept'], gb['rows_kept']],
             fom_baseline=[nb['fom'], gb['fom_om_S8']],
             r_old_LNH=[r_np, BIAS[s]['limber_noRSD_hmcode20'][key(IB0)]['r_old']],
             n_fwd_LNH=[n_of(r_np), BIAS[s]['limber_noRSD_hmcode20'][key(IB0)]['n_fwd']],
             r_fid_baseline=[rf_np, FIDB[s]['baseline'][key(IB0)]['r']],
             fom_LNH=[nt['fom'], gt['fom_om_S8']])
    rel = {k: abs(v[0] - v[1]) / abs(v[1]) for k, v in e.items()}
    e['max_rel_diff'] = max(rel.values())
    maxrel = max(maxrel, e['max_rel_diff'])
    NUMPY_CHECK[s] = e
    print(f"{LABEL[s]:15s} numpy vs getdist: FoM {nb['fom']:.4f}/{gb['fom_om_S8']:.4f}  "
          f"r(LNH) {r_np:.8f}/{e['r_old_LNH'][1]:.8f}  r(fid) {rf_np:.8f}/{e['r_fid_baseline'][1]:.8f}  "
          f"rows {nb['rows_kept']}/{gb['rows_kept']}  max rel diff {e['max_rel_diff']:.2e}")
NUMPY_OK = bool(maxrel < 1e-8 and all(NUMPY_CHECK[s]['rows_kept_baseline'][0] == NUMPY_CHECK[s]['rows_kept_baseline'][1]
                                      for s in SCENARIOS))
print('numpy check OK:', NUMPY_OK)

# %% [markdown]
# ## 10. Convergence of the original chains
#
# From the original folder of each version (read-only): `.checkpoint` (`converged`, `Rminus1_last`,
# `mpi_size`), the last line of `.progress` (N, time, R-1), the number of rows in the files, and the
# cobaya logs in the project's `sbatch/<run>/` folder that contain "The run has converged!".
# The local copies do not contain `.checkpoint` / `.progress`.

# %%
CONV = {}
for s in SCENARIOS:
    CONV[s] = {}
    for c in CHAINS:
        for vname, v in VERS[s][c].items():
            e = dict(primary=v['primary'], original=v['original'])
            o = STATS[(v['rep'], key(IB0))]
            e['rows_raw_total'] = int(sum(o['rows_raw']))
            e['rows_raw'] = o['rows_raw']
            od = v['original']
            if od:
                ck = os.path.join(od, '.checkpoint')
                if os.path.exists(ck):
                    m = (yaml.safe_load(open(ck)) or {}).get('sampler', {}).get('mcmc', {})
                    e.update(converged=m.get('converged'), Rminus1_last=m.get('Rminus1_last'),
                             mpi_size=m.get('mpi_size'))
                pg = os.path.join(od, '.progress')
                if os.path.exists(pg):
                    last = [l for l in open(pg) if l.strip() and not l.startswith('#')][-1].split()
                    e.update(progress_N=int(float(last[0])), progress_time=last[1], progress_Rminus1=float(last[3]))
                proj = os.path.dirname(os.path.dirname(od))
                run = os.path.basename(od).split('_mcmc')[0] + '_mcmc'
                logs = []
                for lf in sorted(glob.glob(os.path.join(proj, 'sbatch', run, '*.out'))):
                    with open(lf, errors='replace') as fh:
                        if any('The run has converged!' in l for l in fh):
                            logs.append(dict(log=lf, mtime=MS.stat(lf)[1]))
                e['converged_logs'] = logs
                if run != os.path.basename(od):
                    e['note'] = (f'original folder renamed ({os.path.basename(od)}); the sbatch/{run}/ logs may '
                                 'belong to the rerun, not to this version')
            else:
                e['note'] = 'no byte-identical original found'
            CONV[s].setdefault(c, {})[vname] = e
            print(f"{LABEL[s]:15s} {c:22s} {'P' if v['primary'] else ' '} converged={e.get('converged')} "
                  f"R-1={e.get('Rminus1_last')} N={e.get('progress_N')} rows={e['rows_raw_total']} "
                  f"logs={len(e.get('converged_logs', []))}  {os.path.basename(od or 'NONE')}")

# %% [markdown]
# ## 11. Write results.json and results.txt

# %%
def sources_summary():
    out = {}
    for s in SCENARIOS:
        out[s] = {}
        for c in CHAINS:
            out[s][c] = {vn: dict(primary=v['primary'], original=v['original'], n_files=v['n_files'],
                                  bytes=v['bytes'], copies=sorted(v['copies']), representative=v['rep'],
                                  txt_sha256={f: h for f, h in v['sig']})
                         for vn, v in VERS[s][c].items()}
    return out


RESULTS = dict(
    task='bias-coverage-all-lcdm-20261212',
    conventions=dict(ignore_rows=BURNINS, paper_ignore_rows=IB0, S8='sigma8*(omegam/0.3)**0.5',
                     covariance='weighted, normalised by sum(w) (getdist)', contours=[0.68, 0.95],
                     metric='r^2 = dmu^T C_ref^-1 dmu; n = sqrt(2) erfinv(1-exp(-r^2/2))',
                     r_old_label='outdated (not coverage-calibrated) raw Mahalanobis r',
                     fom='1/sqrt(det Cov(omegam,S8)); also (omegam,sigma8)', check_values=CHECKS,
                     gauss_cover_targets=[0.6826894921370859, 0.9544997361036416]),
    fiducial=FID, yaml_diff_vs_baseline=YAMLDIFF, sources=sources_summary(),
    chains=CH, bias=BIAS, fiducial_bias=FIDB, flags_burnin=FLAGS,
    paper_sync=PAPER_SYNC, paper_sync_n_match=N_MATCH, paper_sync_n_total=len(PAPER_SYNC),
    fom_setting_search=FOM_SEARCH, candidates_old_r=CANDIDATES, notebook_fiducial_0p107=NB0107,
    numpy_check=NUMPY_CHECK, numpy_check_ok=NUMPY_OK, convergence=CONV,
    missing_originals=sorted(set(missing_orig)),
    leave_one_file_out=LOO, n_empirical=NEMP, burnin_trace=TRACE_OUT,
)
with open(os.path.join(RUNDIR, 'results.json'), 'w') as f:
    json.dump(RESULTS, f, indent=1, sort_keys=True)
RUN_INFO['seconds'] = round(time.time() - T0, 1)
with open(os.path.join(RUNDIR, 'run_info.json'), 'w') as f:
    json.dump(RUN_INFO, f, indent=1)

L = []
L.append('bias-coverage-all-lcdm-20261212: Omega_m-S8 bias significance and FoM, all LCDM approximation chains')
L.append('metric: r^2 = dmu^T C_ref^-1 dmu (posterior means in (omegam,S8)); n = sqrt2 erfinv(1-exp(-r^2/2)).')
L.append('"old r" = raw Mahalanobis r: outdated (not coverage-calibrated); it is what the paper quotes.')
L.append('forward: C_ref = C_baseline (paper direction); reverse: C_ref = C_test; fid: fiducial vs each chain.')
L.append(f'check values: n(r^2=1) = {CHECKS["r2=1"]:.4f}, n(r^2=2.2958) = {CHECKS["r2=2.2958"]:.4f}')
L.append('')
L.append('PAPER SYNC (primary copies, ignore_rows 0.2; bias = old r to 2 decimals, FoM to 2 significant digits)')
L.append(f"{'scenario':15s} {'quantity':30s} {'where':16s} {'paper':>8s} {'reproduced':>11s} {'match':5s} {'n fwd':>6s} {'n rev':>6s}")
for p in PAPER_SYNC:
    if 'fom' in p:
        L.append(f"{p['scenario']:15s} {p['quantity']:30s} {p['where']:16s} {p['paper']:8.2g} {p['fom']:11.1f} "
                 f"{str(p['match']):5s}  (2 s.f. {p['fom_2sig']:.2g}; per-file spread {100 * p['per_file_spread']:.1f}%)")
    else:
        nr = '     -' if p['n_rev'] is None else f"{p['n_rev']:6.3f}"
        L.append(f"{p['scenario']:15s} {p['quantity']:30s} {p['where']:16s} {p['paper']:8.2f} {p['r_old_2dp']:>11s} "
                 f"{str(p['match']):5s} {p['n_fwd']:6.3f} {nr}")
L.append(f'{N_MATCH}/{len(PAPER_SYNC)} paper numbers reproduced')
L.append('')
L.append('FoM SETTING SEARCH (baseline; every version, burn-in, parameter pair)')
for s in SCENARIOS:
    for e in FOM_SEARCH[s]:
        L.append(f"  {LABEL[s]:15s} {'PRIMARY' if e['primary'] else 'other  '} ib={e['ignore_rows']} {e['pair']:10s} "
                 f"{e['fom']:10.1f} -> {e['fom_2sig']:.2g} (paper {PAPER_FOM[s]:.2g}) {'MATCH' if e['matches_paper'] else ''}"
                 f"  {e['version']}")
L.append('')
for s in SCENARIOS:
    L.append(f'== {LABEL[s]}  (fiducial omegam={FID[s]["omegam"]}, sigma8={FID[s]["sigma8"]}, S8={FID[s]["S8"]:.6f})')
    L.append(f"   {'approximation':22s} {'ib':>3s} {'old r':>7s} {'n fwd':>7s} {'n rev':>7s} {'dOm':>9s} {'dS8':>9s}")
    for c in APPROX:
        for ib in BURNINS:
            b = BIAS[s][c][key(ib)]
            L.append(f"   {APPROX_LABEL[c]:22s} {ib:3.1f} {b['r_old']:7.4f} {b['n_fwd']:7.4f} {b['n_rev']:7.4f} "
                     f"{b['dmu'][0]:9.5f} {b['dmu'][1]:9.5f}")
    L.append(f"   {'chain':22s} {'ib':>3s} {'mean Om':>8s} {'mean S8':>8s} {'fid r':>7s} {'fid n':>7s} {'FoM(Om,S8)':>11s} "
             f"{'FoM(Om,s8)':>11s} {'spread':>7s} {'dFoM%':>7s} {'cov68':>6s} {'cov95':>6s}")
    for c in CHAINS:
        for ib in BURNINS:
            o, fb = CH[s][c][key(ib)], FIDB[s][c][key(ib)]
            L.append(f"   {c:22s} {ib:3.1f} {o['mean']['omegam']:8.5f} {o['mean']['S8']:8.5f} {fb['r']:7.4f} {fb['n']:7.4f} "
                     f"{o['fom_om_S8']:11.1f} {o['fom_om_sigma8']:11.1f} {o['per_file_spread_om_S8']:7.3f} "
                     f"{o['dfom_om_S8_pct_vs_baseline']:7.2f} {o['gauss_cover_1sig']:6.3f} {o['gauss_cover_2sig']:6.3f}")
        o = CH[s][c]['0.2']
        L.append(f"   {'':22s}     per-file FoM(Om,S8) at 0.2: " +
                 ' '.join(f"{q['file']}={q['fom_om_S8']:.0f}" for q in o['per_file']))
    L.append('')
L.append('cov68/cov95: weighted fraction of samples inside the own 2D Mahalanobis ellipse d^2<2.2958 / <6.1801')
L.append('(0.683 / 0.954 for a Gaussian posterior; deviations indicate where n is only approximately calibrated).')
L.append('spread = (max-min)/combined of the per-file FoM(Om,S8). dFoM% relative to the baseline of the same scenario.')
L.append('')
L.append(f'BURN-IN FLAGS (|dn|>0.05, |dFoM|>half per-file spread): {len(FLAGS)}')
for f in FLAGS:
    L.append('  ' + json.dumps(f, sort_keys=True))
L.append('')
L.append('LEAVE-ONE-CHAIN-FILE-OUT RANGE OF n (forward metric; [min,max] over dropped files) and EMPIRICAL COVERAGE')
L.append('n_emp = sqrt2 erfinv(F), F = weighted fraction of baseline samples with d^2(C_base, baseline mean) < r^2 (diagnostic only)')
for s in SCENARIOS:
    L.append(f'== {LABEL[s]}')
    L.append(f"   {'case':22s} {'ib':>3s} {'n':>6s} {'drop-base range':>17s} {'drop-test range':>17s} {'n_emp':>6s}")
    for ib in BURNINS:
        for c in APPROX:
            e, ne = LOO[s]['bias'][c][key(ib)], NEMP[s]['bias'][c][key(ib)]
            L.append(f"   {APPROX_LABEL[c]:22s} {ib:3.1f} {BIAS[s][c][key(ib)]['n_fwd']:6.3f} "
                     f"[{e['range_drop_baseline'][0]:6.3f},{e['range_drop_baseline'][1]:6.3f}] "
                     f"[{e['range_drop_test'][0]:6.3f},{e['range_drop_test'][1]:6.3f}] {ne['n_emp']:6.3f}")
        e, ne = LOO[s]['fiducial']['baseline'][key(ib)], NEMP[s]['fiducial'][key(ib)]
        L.append(f"   {'fiducial vs baseline':22s} {ib:3.1f} {FIDB[s]['baseline'][key(ib)]['n']:6.3f} "
                 f"[{e['range'][0]:6.3f},{e['range'][1]:6.3f}] {'':17s} {ne['n_emp']:6.3f}")
L.append('')
L.append('BURN-IN TRACE (primary versions; means relative to the baseline combined mean, in baseline marginal sigma)')
for s, chains in TRACE.items():
    L.append(f'== {LABEL[s]}')
    for ib in TRACE_IB:
        e = TRACE_OUT[s][key(ib)]
        L.append(f"   ib={ib:.1f} baseline mean Om={e['baseline_mean'][0]:.5f} S8={e['baseline_mean'][1]:.5f} "
                 f"sigma=({e['baseline_sigma'][0]:.5f},{e['baseline_sigma'][1]:.5f})  " +
                 '  '.join(f"{APPROX_LABEL[c]}: r={e['chains'][c]['r']:.3f} n={e['chains'][c]['n']:.3f}" for c in chains[1:]))
    for ib in TRACE_IB:
        e = TRACE_OUT[s][key(ib)]
        for c in chains:
            ce = e['chains'][c]
            L.append(f"   ib={ib:.1f} {c:22s} combined ({ce['mean_in_base_sigma'][0]:+.3f},{ce['mean_in_base_sigma'][1]:+.3f})  "
                     + ' '.join(f"{f}:({v[0]:+.2f},{v[1]:+.2f};w={ce['file_weight_fraction'][f]:.2f})"
                                for f, v in ce['file_mean_in_base_sigma'].items()))
            if c != 'baseline':
                L.append(f"   {'':6s} {'':22s} n with baseline file dropped: " +
                         ' '.join(f"{f}:{v:.3f}" for f, v in ce['n_drop_baseline_file'].items()))
L.append('')
L.append('OLD r FOR EVERY COMBINATION OF CHAIN VERSIONS (ignore_rows 0.2)')
for s in SCENARIOS:
    if any(len(VERS[s][c]) > 1 for c in CHAINS):
        for e in CANDIDATES[s]:
            L.append(f"  {LABEL[s]:15s} {e['quantity']:30s} r={e['r_old']:.4f} paper={e['paper']:.2f} "
                     f"{'MATCH' if e['match'] else 'no   '} base={e['baseline_version']} test={e['test_version'] or '-'}")
L.append('')
L.append('"Fiducial 0.107" in contours_roman_real_fourier_lcdm/plot.ipynb = Roman-Harmonic chain mean vs Roman-Real baseline mean, C_real_base:')
for c, e in NB0107.items():
    L.append(f"  {c:9s} r={e['r']:.4f} printed={e['printed']} match={e['match']}")
L.append('')
L.append(f'NUMPY CHECK (baseline and Limber+noRSD+HMCode, ignore_rows 0.2): ok={NUMPY_OK}')
for s in SCENARIOS:
    e = NUMPY_CHECK[s]
    L.append(f"  {LABEL[s]:15s} FoM {e['fom_baseline'][0]:.6f} vs {e['fom_baseline'][1]:.6f}; r(LNH) {e['r_old_LNH'][0]:.10f} vs "
             f"{e['r_old_LNH'][1]:.10f}; r(fid) {e['r_fid_baseline'][0]:.10f} vs {e['r_fid_baseline'][1]:.10f}; "
             f"max rel diff {e['max_rel_diff']:.1e}")
L.append('')
L.append('CONVERGENCE (original folders)')
for s in SCENARIOS:
    for c in CHAINS:
        for vn, e in CONV[s][c].items():
            L.append(f"  {LABEL[s]:15s} {c:22s} {'PRIMARY' if e['primary'] else 'other  '} converged={e.get('converged')} "
                     f"R-1={e.get('Rminus1_last')} mpi={e.get('mpi_size')} N={e.get('progress_N')} rows={e['rows_raw_total']} "
                     f"logs_with_converged={len(e.get('converged_logs', []))} {vn}")
L.append('')
L.append('VERSIONS AND COPIES (sha256 of each file in data/SOURCES)')
for s in SCENARIOS:
    for c in CHAINS:
        for vn, v in VERS[s][c].items():
            L.append(f"  {LABEL[s]:15s} {c:22s} {'PRIMARY' if v['primary'] else 'other  '} {v['n_files']} files "
                     f"{v['bytes']} B orig={vn}")
            for cd in sorted(v['copies']):
                L.append(f'      copy ../{cd}')
TXT = '\n'.join(L) + '\n'
with open(os.path.join(RUNDIR, 'results.txt'), 'w') as f:
    f.write(TXT)
print(TXT)

# %% [markdown]
# ## 12. Final status
#
# The script ends with `SCRIPT_RESULT: OK` only if every paper number is reproduced, the NumPy check
# agrees with getdist, and all numbers are finite.

# %%
def all_finite(x):
    if isinstance(x, dict):
        return all(all_finite(v) for v in x.values())
    if isinstance(x, list):
        return all(all_finite(v) for v in x)
    if isinstance(x, float):
        return np.isfinite(x)
    return True


ok = (N_MATCH == len(PAPER_SYNC)) and NUMPY_OK and all_finite(CH) and all_finite(BIAS) and all_finite(FIDB)
print(f'paper numbers reproduced: {N_MATCH}/{len(PAPER_SYNC)}; numpy ok: {NUMPY_OK}; finite: {all_finite(CH)}')
print(f'elapsed {time.time() - T0:.0f} s')
print('SCRIPT_RESULT:', 'OK' if ok else 'FAILED')
if not ok and not IN_NOTEBOOK:
    sys.exit(1)
