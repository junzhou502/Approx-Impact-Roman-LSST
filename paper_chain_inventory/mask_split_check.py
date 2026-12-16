#!/usr/bin/env python
"""Rubin-Harmonic baseline: did the lsst_fourier mask change mid-run, and does it matter?

Task chain-inventory-paper-20261214, audit round 1, caveat 1 (items a-e).

Background. cocoa_caslake/Cocoa/projects/lsst_fourier/data/lsst_Y3.mask (the mask of the
Rubin-Harmonic baseline chain lsst_lcdm_baseline_mcmc) was last written 2026-05-13 10:44:58.
The baseline ran in three jobs: 49448147 (05-09 23:37 .. 05-11 23:37, TIMEOUT), 49523145
(05-12 12:45 .. 05-13 13:03, CANCELLED) and 49577762 (05-13 13:04 .. 23:44, resume, COMPLETED).
CosmoLike reads the mask once, when the likelihood is initialised at job start. So rows written
by 49448147/49523145 used the mask on disk before 05-13 10:44:58 (segment A) and rows written by
49577762 used the current mask (segment B).

(a) Split. The resume log of 49577762 prints, per rank, "Loaded <n> sample points from .../<k>.txt":
    these are the rows each file had when the resumed job started, i.e. the exact per-file A/B
    boundary. It is cross-checked against the last "Progress @" accepted count of 49523145 and the
    first one of 49577762 for the same rank, and against .progress N before/after the resume.
(b) Weighted mean (Om, S8), Cov, FoM per segment and per file; comparison with the four
    approximation chains, the legacy baseline and the per-file spread.
(c) Forward/reverse n of the four approximations with A or B as the baseline.
(d) Per scenario (Roman-Real, Roman-Harmonic, Rubin-Real, and Rubin-Harmonic for completeness):
    did any likelihood input change between the baseline run and the approximation runs.
(e) Proposal for a decisive re-evaluation check (text only; nothing is run).

Plain NumPy/pandas on the byte-identical local copies (by relative path, as the other folders).
Outputs: mask_split_check.json, mask_split_check.txt (refuses to overwrite either).
"""
import os, sys, re, json, glob, hashlib, subprocess, datetime as dt
import numpy as np
import pandas as pd
from scipy.special import erfinv

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.dirname(HERE)
JZ = '/project/chihway/junzhou'
CAS = f'{JZ}/cocoa_caslake/Cocoa/projects/lsst_fourier'
LOCAL = f'{PLOTS}/contours_lsst_fourier_lcdm/data'
BASE = 'lsst_lcdm_baseline_mcmc'
APPROX = {'limber': 'lsst_lcdm_limber_mcmc', 'noRSD': 'lsst_lcdm_noRSD_mcmc',
          'hmcode20': 'lsst_lcdm_hmcode20_mcmc', 'limber_noRSD_hmcode20': 'lsst_lcdm_limber_noRSD_hmcode20_mcmc'}
LEGACY = f'{LOCAL}/legacy/{BASE}'
SB = f'{CAS}/sbatch/{BASE}'
LOG_RESUME = f'{SB}/{BASE}_49577762.out'
LOG_PREV = f'{SB}/{BASE}_49523145.out'
MASK_NOW, MASK_LEG = f'{CAS}/data/lsst_Y3.mask', f'{CAS}/data/lsst_Y3_legacy.mask'
BURN = 0.2
OUT_JSON, OUT_TXT = f'{HERE}/mask_split_check.json', f'{HERE}/mask_split_check.txt'
BIAS_RESULTS = f'{PLOTS}/bias_coverage_all_lcdm/results.json'
SOURCES = f'{PLOTS}/bias_coverage_all_lcdm/data/SOURCES'

lines = []
def say(s=''):
    print(s, flush=True); lines.append(s)

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()

# ---------------------------------------------------------------- statistics
def read_chain(d):
    files = sorted(glob.glob(f'{d}/[0-9]*.txt'), key=lambda p: int(os.path.basename(p)[:-4]))
    out = []
    for p in files:
        cols = open(p).readline().lstrip('#').split()
        use = ['weight', 'minuslogpost', 'omegam', 'sigma8', 'chi2']
        df = pd.read_csv(p, sep=r'\s+', comment='#', header=None, names=cols, usecols=use, engine='c')
        a = {k: df[k].to_numpy(float) for k in use}
        a['S8'] = a['sigma8'] * np.sqrt(a['omegam'] / 0.3)
        a['file'] = os.path.basename(p); a['nrows'] = len(df)
        out.append(a)
    return out

def stats(parts, pars=('omegam', 'S8')):
    """parts: list of (chain-file dict, slice). Weighted mean/cov (normalised by sum w), FoM."""
    w = np.concatenate([c['weight'][s] for c, s in parts])
    x = np.vstack([np.concatenate([c[p][s] for c, s in parts]) for p in pars])
    W = w.sum()
    mu = (x * w).sum(1) / W
    dx = x - mu[:, None]
    C = (dx * w) @ dx.T / W
    chi2 = np.concatenate([c['chi2'][s] for c, s in parts])
    return dict(rows=int(len(w)), weight_sum=float(W), mean=mu.tolist(), cov=C.tolist(),
                sd=np.sqrt(np.diag(C)).tolist(), fom=float(1 / np.sqrt(np.linalg.det(C))),
                chi2_wmean=float((chi2 * w).sum() / W), chi2_min=float(chi2.min()) if len(chi2) else None)

def seg_stats(chain, slicer):
    parts = [(c, slicer(i, c)) for i, c in enumerate(chain)]
    comb = stats(parts)
    comb['fom_om_sigma8'] = stats(parts, ('omegam', 'sigma8'))['fom']
    per = [stats([p]) for p in parts]
    foms = [p['fom'] for p in per]
    comb['per_file'] = [dict(file=c['file'], rows=p['rows'], weight_sum=p['weight_sum'], mean=p['mean'],
                             sd=p['sd'], fom=p['fom'], chi2_wmean=p['chi2_wmean']) for (c, _), p in zip(parts, per)]
    comb['per_file_spread'] = float((max(foms) - min(foms)) / comb['fom'])
    return comb

def nsig(mu_test, mu_ref, C):
    d = np.asarray(mu_test) - np.asarray(mu_ref)
    r2 = float(d @ np.linalg.solve(np.asarray(C), d))
    return float(np.sqrt(2) * erfinv(-np.expm1(-r2 / 2))), float(np.sqrt(r2))

def burn(c, frac=BURN):
    return int(round(c['nrows'] * frac))

# ---------------------------------------------------------------- main
def main():
    for p in (OUT_JSON, OUT_TXT):
        if os.path.exists(p):
            sys.exit(f'refusing to overwrite {p}')
    res = dict(task='chain-inventory-paper-20261214 audit round 1 caveat 1',
               generated=dt.datetime.now().astimezone().isoformat(timespec='seconds'),
               job=os.environ.get('SLURM_JOB_ID'), burn_in=BURN, checks={})
    ok = True
    say('# Rubin-Harmonic baseline mask split check (mask_split_check.py)')
    say(f'generated {res["generated"]}  job {res["job"]}')

    # ---- 0. local copies are the originals (SOURCES sha256, recomputed here for the baseline)
    src = pd.read_csv(SOURCES, sep='\t', comment='#')
    say('\n## 0. inputs')
    hashes = {}
    for name in [BASE] + list(APPROX.values()):
        rows = src[src.copy_dir == f'contours_lsst_fourier_lcdm/data/{name}']
        for f in sorted(glob.glob(f'{LOCAL}/{name}/[0-9]*.txt')):
            r = rows[rows.file == os.path.basename(f)]
            ref = r.sha256.iloc[0] if len(r) else None
            same_orig = bool(len(r) and r['match'].iloc[0] == 'identical')
            if name == BASE:
                h = sha256(f); hashes[f'{name}/{os.path.basename(f)}'] = h
                good = (h == ref) and same_orig
            else:  # size+mtime vs SOURCES (sha256 of these was established by job 65052860)
                stt = os.stat(f)
                good = bool(len(r)) and int(r['size'].iloc[0]) == stt.st_size and same_orig
            ok &= good
            if not good:
                say(f'  MISMATCH {name}/{os.path.basename(f)}')
    say(f'  baseline local copy sha256 recomputed = SOURCES and SOURCES says identical to original: '
        f'{all(hashes[k] == src[(src.copy_dir == "contours_lsst_fourier_lcdm/data/" + BASE) & (src.file == k.split("/")[1])].sha256.iloc[0] for k in hashes)}')
    res['baseline_sha256'] = hashes

    # ---- 1. boundary (a)
    say('\n## a. A/B boundary per file')
    loaded = {}
    for l in open(LOG_RESUME):
        m = re.search(r'\[(\d+) : samplecollection\] Loaded (\d+) sample points from .*/(\d+)\.txt', l)
        if m:
            loaded[int(m.group(3))] = dict(rank=int(m.group(1)), n=int(m.group(2)))
    def progress(log, first):
        d = {}
        for l in open(log):
            m = re.search(r'\[(\d+) : mcmc\] Progress @ (\S+ \S+) : (\d+) steps taken, and (\d+) accepted', l)
            if m:
                r = int(m.group(1))
                if first and r in d:
                    continue
                d[r] = dict(time=m.group(2), steps=int(m.group(3)), accepted=int(m.group(4)))
        return d
    prev_last, res_first = progress(LOG_PREV, False), progress(LOG_RESUME, True)
    prog = [l.split() for l in open(f'{CAS}/chains/{BASE}/.progress') if l.strip() and not l.startswith('#')]
    base = read_chain(f'{LOCAL}/{BASE}')
    bnd = {}
    for i, c in enumerate(base):
        k = i + 1
        L = loaded[k]
        bnd[i] = L['n']
        same = prev_last[L['rank']]['accepted'] == L['n'] == res_first[L['rank']]['accepted']
        ok &= same and L['rank'] == i
        say(f'  {k}.txt rank {L["rank"]}: Loaded {L["n"]} (49577762 log); 49523145 last Progress {prev_last[L["rank"]]["time"]} '
            f'accepted {prev_last[L["rank"]]["accepted"]}; 49577762 first Progress {res_first[L["rank"]]["time"]} accepted '
            f'{res_first[L["rank"]]["accepted"]}; consistent={same}; rows in file {c["nrows"]} -> A={L["n"]}, B={c["nrows"] - L["n"]}')
    nA, nB = sum(bnd.values()), sum(c['nrows'] for c in base) - sum(bnd.values())
    around = [p for p in prog if '2026-05-13T12:00' <= p[1] <= '2026-05-13T14:00']
    say(f'  total A={nA}, B={nB}, rows={nA + nB}')
    say('  .progress entries 05-13 12:00-14:00 (N, timestamp, R-1): ' + '; '.join(f'{float(p[0]):.0f} {p[1][:19]} {p[3]}' for p in around))
    say(f'  check: last N before the resume <= A total <= first N after: '
        f'{max(float(p[0]) for p in around if p[1] < "2026-05-13T13:04") <= nA <= min(float(p[0]) for p in around if p[1] > "2026-05-13T13:04")}')
    rm1 = [(p[1][:16], float(p[3])) for p in prog if p[3] != 'NaN']
    res['Rminus1_trace'] = rm1
    lastA = [r for t, r in rm1 if t < '2026-05-13T13:04']
    say(f'  R-1 at the last checkpoint before the resume: {lastA[-1]:.3f} (min over A {min(lastA):.3f}); final R-1 {rm1[-1][1]:.4f}')
    res['boundary'] = dict(rows_per_file=[c['nrows'] for c in base], A_rows_per_file=[bnd[i] for i in range(len(base))],
                           B_rows_per_file=[c['nrows'] - bnd[i] for i, c in enumerate(base)], A_total=nA, B_total=nB,
                           loaded=loaded, prev_last=prev_last, resume_first=res_first,
                           progress_0513=[p[:2] for p in around])
    say('  rule: row j (0-based, data rows only) of file k is in A if j < Loaded_k, else in B. The boundary is exact:')
    say('  cobaya loads the existing file on resume and appends. Uncertain: which mask A used (see masks line) and the code:')
    say('  the cocoa_caslake core folder cosmolike_core was created 2026-05-13 13:00:50, 4 min before the 13:04 resume; the')
    say('  interface .so in use then is gone (current .so 2026-10-01), so a rebuild between 13:00 and 13:04 cannot be excluded.')
    say('  A-vs-B differences therefore measure "mask change, plus possibly a core change", not the mask alone.')

    # mask content
    mn = np.loadtxt(MASK_NOW); ml = np.loadtxt(MASK_LEG)
    added = np.where((mn[:, 1] != 0) & (ml[:, 1] == 0))[0]; removed = np.where((mn[:, 1] == 0) & (ml[:, 1] != 0))[0]
    blocks = dict(ss=(0, 300), gs=(300, 1300), gg=(1300, 1500))  # 15*20, 50*20, 10*20 (lsst_mcmc.dataset)
    blk = {b: dict(legacy=int((ml[lo:hi, 1] != 0).sum()), now=int((mn[lo:hi, 1] != 0).sum())) for b, (lo, hi) in blocks.items()}
    say(f'  masks: legacy {int((ml[:, 1] != 0).sum())} unmasked, now {int((mn[:, 1] != 0).sum())}; added {len(added)}, removed {len(removed)}; per block {blk}')
    res['masks'] = dict(legacy_sha256=sha256(MASK_LEG), now_sha256=sha256(MASK_NOW), n_legacy=int((ml[:, 1] != 0).sum()),
                        n_now=int((mn[:, 1] != 0).sum()), added=len(added), removed=len(removed), per_block=blk)

    # ---- 2. segment statistics (b)
    say('\n## b. segment statistics (Om, S8); weights = cobaya weight column, Cov normalised by sum(w)')
    seg = {
        'full_burn0.2': lambda i, c: slice(burn(c), None),
        'A_burn0.2': lambda i, c: slice(burn(c), bnd[i]),
        'A_burn0.2_first_half': lambda i, c: slice(burn(c), (burn(c) + bnd[i]) // 2),
        'A_burn0.2_second_half': lambda i, c: slice((burn(c) + bnd[i]) // 2, bnd[i]),
        'A_last_lenB': lambda i, c: slice(bnd[i] - (c['nrows'] - bnd[i]), bnd[i]),
        'B': lambda i, c: slice(bnd[i], None),
        'B_drop10pct': lambda i, c: slice(bnd[i] + int(round(0.1 * (c['nrows'] - bnd[i]))), None),
        'B_drop20pct': lambda i, c: slice(bnd[i] + int(round(0.2 * (c['nrows'] - bnd[i]))), None),
        'B_first_half': lambda i, c: slice(bnd[i], (bnd[i] + c['nrows']) // 2),
        'B_second_half': lambda i, c: slice((bnd[i] + c['nrows']) // 2, None),
    }
    S = {k: seg_stats(base, f) for k, f in seg.items()}
    approx = {k: read_chain(f'{LOCAL}/{v}') for k, v in APPROX.items()}
    SA = {k: seg_stats(ch, lambda i, c: slice(burn(c), None)) for k, ch in approx.items()}
    leg = read_chain(LEGACY)
    SL = seg_stats(leg, lambda i, c: slice(burn(c), None))
    hdr = f'  {"segment":24s} {"rows":>7s} {"Om":>9s} {"S8":>9s} {"sd_Om":>8s} {"sd_S8":>8s} {"FoM":>9s} {"spread":>6s}  per-file FoM'
    say(hdr)
    def row(name, s):
        say(f'  {name:24s} {s["rows"]:7d} {s["mean"][0]:9.6f} {s["mean"][1]:9.6f} {s["sd"][0]:8.5f} {s["sd"][1]:8.5f} '
            f'{s["fom"]:9.0f} {s["per_file_spread"]:6.3f}  ' + ' '.join(f'{p["fom"]:.0f}' for p in s['per_file']))
    for k, s in S.items():
        row('baseline ' + k, s)
    for k, s in SA.items():
        row(k, s)
    row('legacy baseline', SL)
    res['segments'] = S; res['approximations'] = SA; res['legacy_baseline'] = SL

    # reproduce published numbers
    br = json.load(open(BIAS_RESULTS))
    pub_fom = br['chains']['lsst_fourier']['baseline']['0.2']['fom_om_S8']
    pub_n = {k: br['bias']['lsst_fourier'][k]['0.2']['n_fwd'] for k in APPROX}
    rep_fom = abs(S['full_burn0.2']['fom'] / pub_fom - 1) < 1e-6
    say(f'\n  check: full-file FoM {S["full_burn0.2"]["fom"]:.1f} vs results.json {pub_fom:.1f} -> match={rep_fom}')
    ok &= rep_fom
    res['checks']['reproduce_full_fom'] = rep_fom

    # A vs B
    nBA, rBA = nsig(S['B']['mean'], S['A_burn0.2']['mean'], S['A_burn0.2']['cov'])
    nAB, rAB = nsig(S['A_burn0.2']['mean'], S['B']['mean'], S['B']['cov'])
    say(f'  B mean vs A (C_A): n={nBA:.3f} (r={rBA:.3f}); A mean vs B (C_B): n={nAB:.3f} (r={rAB:.3f})')
    say(f'  FoM ratio B/A = {S["B"]["fom"] / S["A_burn0.2"]["fom"]:.3f}; B/A_last_lenB = {S["B"]["fom"] / S["A_last_lenB"]["fom"]:.3f}; '
        f'A 2nd/1st half = {S["A_burn0.2_second_half"]["fom"] / S["A_burn0.2_first_half"]["fom"]:.3f}; '
        f'B 2nd/1st half = {S["B_second_half"]["fom"] / S["B_first_half"]["fom"]:.3f}')
    res['A_vs_B'] = dict(n_B_vs_A=nBA, r_B_vs_A=rBA, n_A_vs_B=nAB, r_A_vs_B=rAB,
                         fom_ratio_B_over_A=S['B']['fom'] / S['A_burn0.2']['fom'])

    # chi2 at the boundary
    say('\n  chi2 column around the boundary (per file: weighted mean chi2 of the last/first 2000 rows; row before/after):')
    cb = []
    for i, c in enumerate(base):
        b = bnd[i]
        lastA = np.average(c['chi2'][b - 2000:b], weights=c['weight'][b - 2000:b])
        firstB = np.average(c['chi2'][b:b + 2000], weights=c['weight'][b:b + 2000])
        cb.append(dict(file=c['file'], chi2_last2000A=lastA, chi2_first2000B=firstB, chi2_row_before=c['chi2'][b - 1],
                       chi2_row_after=c['chi2'][b], omegam_before=c['omegam'][b - 1], omegam_after=c['omegam'][b]))
        say(f'   {c["file"]}: {lastA:.2f} -> {firstB:.2f}; row {b - 1}: chi2 {c["chi2"][b - 1]:.3f} Om {c["omegam"][b - 1]:.6f} | '
            f'row {b}: chi2 {c["chi2"][b]:.3f} Om {c["omegam"][b]:.6f}')
    res['chi2_boundary'] = cb

    # ---- 3. forward n with A or B as baseline (c)
    say('\n## c. Rubin-Harmonic approximations: n with different baseline segments (test = approximation, burn-in 0.2)')
    say(f'  {"approximation":24s} {"published":>9s} ' + ' '.join(f'{k:>22s}' for k in ('full_burn0.2', 'A_burn0.2', 'B', 'B_drop20pct')))
    tab = {}
    for k, s in SA.items():
        d = {}
        for ref in ('full_burn0.2', 'A_burn0.2', 'A_last_lenB', 'B', 'B_drop10pct', 'B_drop20pct'):
            nf, rf = nsig(s['mean'], S[ref]['mean'], S[ref]['cov'])
            nr, rr = nsig(s['mean'], S[ref]['mean'], s['cov'])
            d[ref] = dict(n_fwd=nf, r_fwd_outdated=rf, n_rev=nr, dfom_pct=100 * (s['fom'] / S[ref]['fom'] - 1))
        tab[k] = d
        say(f'  {k:24s} {pub_n[k]:9.3f} ' + ' '.join(f'{d[r]["n_fwd"]:8.3f} (rev {d[r]["n_rev"]:5.3f}) ' for r in ('full_burn0.2', 'A_burn0.2', 'B', 'B_drop20pct')))
    rep_n = all(abs(tab[k]['full_burn0.2']['n_fwd'] - pub_n[k]) < 1e-6 for k in APPROX)
    say(f'  check: full-file forward n reproduce results.json (1.461/1.812/0.735/2.669): {rep_n}')
    ok &= rep_n
    res['checks']['reproduce_published_n'] = rep_n
    say('  dFoM (%) of each approximation vs baseline segment:')
    for k in SA:
        say(f'   {k:24s} ' + ' '.join(f'{r}={tab[k][r]["dfom_pct"]:+.1f}' for r in ('full_burn0.2', 'A_burn0.2', 'B', 'B_drop20pct')))
    say(f'  baseline FoM: full {S["full_burn0.2"]["fom"]:.0f}, A {S["A_burn0.2"]["fom"]:.0f}, B {S["B"]["fom"]:.0f}, '
        f'B_drop20pct {S["B_drop20pct"]["fom"]:.0f}; legacy {SL["fom"]:.0f}')
    res['n_by_baseline_segment'] = tab

    # ---- 4. inputs between baseline and approximation runs (d)
    say('\n## d. likelihood inputs: changed between the baseline run and the approximation runs?')
    res['inputs_between_runs'] = inputs_between_runs()
    for l in res['inputs_between_runs']['lines']:
        say('  ' + l)

    # ---- 5. proposal (e)
    say('\n## e. proposed decisive check (not run)')
    for l in PROPOSAL:
        say('  ' + l)

    # ---- finite / sanity
    flat = json.dumps(res, default=float)
    fin = ('NaN' not in flat) and ('Infinity' not in flat)
    res['checks']['finite'] = fin
    ok &= fin
    res['result'] = 'OK' if ok else 'FAILED'
    json.dump(res, open(OUT_JSON, 'w'), indent=1, default=float)
    open(OUT_TXT, 'w').write('\n'.join(lines) + f'\n\nMASK_SPLIT_RESULT: {res["result"]}\n')
    print(f'MASK_SPLIT_RESULT: {res["result"]}')


def git(repo, *a):
    return subprocess.run(['git', '-C', repo, *a], capture_output=True, text=True).stdout


def index_stat(path):
    """git index entry (inode, mtime) for a tracked file, and the file in the same folder with that inode now."""
    repo = subprocess.run(['git', '-C', os.path.dirname(path), 'rev-parse', '--show-toplevel'],
                          capture_output=True, text=True).stdout.strip()
    if not repo:
        return None
    rel = os.path.relpath(path, repo)
    out = git(repo, 'ls-files', '--debug', '--', rel)
    m_t = re.search(r'mtime: (\d+):', out); m_i = re.search(r'ino: (\d+)', out)
    if not (m_t and m_i):
        return dict(repo=repo, tracked=False)
    ino, mt = int(m_i.group(1)), int(m_t.group(1))
    now = None
    for f in os.listdir(os.path.dirname(path)):
        q = os.path.join(os.path.dirname(path), f)
        if os.path.isfile(q) and os.stat(q).st_ino == ino:
            now = dict(path=q, mtime=dt.datetime.fromtimestamp(int(os.stat(q).st_mtime)).astimezone().isoformat(),
                       sha256=sha256(q), same_mtime_as_index=int(os.stat(q).st_mtime) == mt)
    head = subprocess.run(['git', '-C', repo, 'show', f'HEAD:{rel}'], capture_output=True).stdout
    return dict(repo=repo, tracked=True, index_inode=ino,
                index_mtime=dt.datetime.fromtimestamp(mt).astimezone().isoformat(),
                head_sha256=hashlib.sha256(head).hexdigest(), file_with_index_inode_now=now,
                head_commit=git(repo, 'log', '-1', '--format=%h %ci', '--', rel).strip())


def siblings(path, sha, t0):
    """Files with the same project-relative name (or name_legacy / .._legacy) in the three installs whose sha256
    equals `sha` and whose mtime is before t0 (i.e. that content existed, unmodified, before the window)."""
    rel = path.split('/Cocoa/')[1]
    stem, ext = os.path.splitext(rel)
    out = []
    for inst in (f'{JZ}/cocoa_approx/Cocoa', f'{JZ}/cocoa_caslake/Cocoa', f'{JZ}/Code-comparison/cocoa/Cocoa'):
        for r in (rel, rel + '_legacy', stem + '_legacy' + ext):
            q = f'{inst}/{r}'
            if q == path or not os.path.isfile(q):
                continue
            mt = dt.datetime.fromtimestamp(os.stat(q).st_mtime)
            if mt < t0 and sha256(q) == sha:
                out.append(dict(path=q, mtime=mt.isoformat()))
    return out


def inputs_between_runs():
    inv = json.load(open(f'{HERE}/inventory.json'))
    keys = ['dataset', 'data_file', 'cov_file', 'mask_file', 'nz_lens_file', 'nz_source_file']
    out = dict(lines=[], scenarios={})
    out['lines'].append('window = [baseline first job start, latest end of baseline or approximation runs]; every job (incl. resumes)')
    out['lines'].append('re-reads the inputs at start, so a change anywhere in the window would matter. An input is "unchanged" if every')
    out['lines'].append('file used (all installs) has the same sha256 now and an mtime before the window start; otherwise the git')
    out['lines'].append('index (inode + mtime recorded when the file was committed, 2026-03-20) is used to show what was on disk.')
    for scen in ('Roman-Real', 'Roman-Harmonic', 'Rubin-Real', 'Rubin-Harmonic'):
        ch = [c for c in inv['chains'] if c['primary'] and c['scenario'] == scen]
        base = [c for c in ch if c['role'] == 'baseline'][0]
        t0 = dt.datetime.fromisoformat(base['run']['start'].replace(' ', 'T'))
        t1 = max(dt.datetime.fromisoformat(c['run']['end'].replace(' ', 'T')) for c in ch)
        rec = dict(window=[t0.isoformat(), t1.isoformat()], inputs={})
        flags = []
        for k in keys:
            files = {}
            for c in ch:
                for f in c['data_files']:
                    if f['key'] == k:
                        files.setdefault(f['path'], dict(f, used_by=[]))['used_by'].append(c['setup'])
            shas = {f['sha256'] for f in files.values()}
            info = []
            for p, f in files.items():
                mt = dt.datetime.fromisoformat(f['mtime'])
                state = 'before' if mt < t0 else ('during' if mt <= t1 else 'after')
                e = dict(path=p, sha256=f['sha256'], mtime=f['mtime'], vs_window=state, used_by=f['used_by'])
                if state != 'before':
                    e['git_index'] = index_stat(p)
                info.append(e)
            # verdict
            verdict = 'unchanged'
            why = []
            for e in info:
                if e['vs_window'] == 'before':
                    continue
                gi = e.get('git_index') or {}
                fw = gi.get('file_with_index_inode_now') or {}
                pre = fw.get('same_mtime_as_index') and dt.datetime.fromisoformat(gi['index_mtime']).replace(tzinfo=None) < t0 \
                    and fw.get('sha256') == gi.get('head_sha256')
                if e['vs_window'] == 'during':
                    verdict = 'CHANGED'
                    why.append(f'{os.path.basename(e["path"])} written {e["mtime"]} inside the window')
                    if pre:
                        why.append(f'  before that: git index records inode {gi["index_inode"]} mtime {gi["index_mtime"][:19]} for this path '
                                   f'(HEAD {gi.get("head_commit")}); that inode is now {os.path.basename(fw["path"])}, same mtime, sha256 '
                                   f'= HEAD {gi["head_sha256"][:12]}; the current file is a different inode '
                                   f'({os.stat(e["path"]).st_ino}), i.e. the committed file was renamed and a new file written')
                elif pre:
                    why.append(f'{e["path"].split("/Cocoa/")[1]} mtime {e["mtime"][:10]} is after the window; git index records inode '
                               f'{gi["index_inode"]} mtime {gi["index_mtime"][:19]} (before window), that inode is now '
                               f'{os.path.basename(fw["path"])} with the same mtime and sha256 = HEAD {gi["head_sha256"][:12]}')
                    e['content_in_window'] = gi['head_sha256']
                else:
                    sib = siblings(e['path'], e['sha256'], t0)
                    e['siblings_same_sha_before_window'] = sib
                    head_same = gi.get('head_sha256') == e['sha256']
                    if sib and head_same:
                        verdict = 'PROBABLY UNCHANGED (circumstantial)'
                        why.append(f'{e["path"].split("/Cocoa/")[1]} last written {e["mtime"][:19]}, after the window, with content = git '
                                   f'HEAD {gi.get("head_commit")} ({e["sha256"][:12]}); the git index stat was refreshed later '
                                   f'(index mtime {gi.get("index_mtime", "")[:19]}), so it does not date the content; the same content '
                                   f'exists unmodified since before the window in: ' + ', '.join(f'{s["path"]} ({s["mtime"][:19]})' for s in sib)
                                   + '. Content during the window is the same unless the file was changed and then restored.')
                        e['content_in_window'] = e['sha256']
                    else:
                        verdict = 'NOT ESTABLISHED'
                        why.append(f'{e["path"]} written after the window; content during the window not established')
            used = {e.get('content_in_window', e['sha256']) for e in info}
            if len(used) > 1:
                verdict = 'DIFFERS'
                why.append(f'different contents across the runs: {sorted(s[:12] for s in used)}')
            rec['inputs'][k] = dict(verdict=verdict, files=info, notes=why)
            flags.append((k, verdict, why))
        bad = [f for f in flags if f[1] != 'unchanged']
        line = f'{scen}: window {t0:%Y-%m-%d %H:%M} .. {t1:%Y-%m-%d %H:%M}; ' + \
               ('all 6 inputs unchanged' if not bad else '; '.join(f'{k} {v}' for k, v, _ in bad))
        out['lines'].append(line)
        for k, v, why in flags:
            for w in why:
                out['lines'].append(f'    {k}: {w}')
        # code (not a data input, listed for completeness; from inventory.json git_at_run)
        code = {}
        for c in ch:
            cc = c['git_at_run'].get('cosmolike_core', {})
            key = (c['install'], cc.get('state', '?')[:110])
            code.setdefault(key, []).append(c['setup'] + (' [core replaced during this run]' if cc.get('replaced_during_run') else ''))
        for (inst, st), who in code.items():
            out['lines'].append(f'    code: {inst}: {st} <- {", ".join(who)}')
        rec['code'] = [dict(install=i, core_state=s, chains=w) for (i, s), w in code.items()]
        rec['verdict_line'] = line
        out['scenarios'][scen] = rec
    return out


PROPOSAL = [
    'Goal: show directly which mask (and which code) produced segment A and segment B, by recomputing chi2 at chain',
    'rows and comparing with the stored chi2__lsst_fourier.combo_3x2pt column.',
    'Design (2 x 2 + calibration): ~20 rows of A (post burn-in, spread over the 4 files) and ~20 rows of B, each',
    'evaluated with lsst_Y3_legacy.mask (652 points) and lsst_Y3.mask (919 points); plus ~20 rows of an approximation',
    'chain run entirely after 2026-05-13 13:00 with the 919 mask in its own configuration (code-change calibration).',
    'How: one Intel job (kicp or caslake, Gold 6248R guard) on cocoa_caslake, cobaya get_model from each chain\'s',
    'updated.yaml, with two dataset files that differ only in mask_file, written to a new folder under plots/ and passed',
    'through the yaml path/data_file (never edit projects/lsst_fourier/data/); Model.loglikes at the row\'s sampled',
    'parameters (cocoa-usage skill pattern); one CoCoA job on cocoa_caslake at a time (stop_cocoa.sh).',
    'Expected if the mask changed at the resume: A rows reproduce their stored chi2 only with the 652 mask, B rows only',
    'with the 919 mask; the 267 added points change chi2 by a clearly larger amount than the code difference.',
    'Caveats: (1) the code is not the code that wrote the chain: the cocoa_caslake core folder cosmolike_core was created',
    '2026-05-13 13:00:50 (4 min before the 13:04 resume; the earlier core is presumably cosmolike_core_legacy, CosmoLike',
    '5df93dc + 14 modified files) and the lsst_fourier interface .so now on disk was built 2026-10-01 20:24; whether the',
    '.so was rebuilt between 13:00 and 13:04 is not recorded. So no row will match to round-off; the calibration rows',
    'measure the code effect, and the test is only decisive if the mask effect is much larger. (2) To also separate',
    'code from mask for segment A one would rebuild the interface against cosmolike_core_legacy; that changes the',
    'install (symlinks + .so) and needs the user\'s authorisation, or a separate copy of the install (quota is ~90% full).',
    '(3) Cost: ~60 rows x 2 masks ~ 120 likelihood evaluations, minutes on 8 cores, no build needed for the current code.',
]

if __name__ == '__main__':
    main()
