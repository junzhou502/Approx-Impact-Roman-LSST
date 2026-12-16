#!/usr/bin/env python3
"""Inventory of every MCMC chain behind the paper draft, and an audit of which plot program feeds
each paper figure / chain-based number (task chain-inventory-paper-20261214).

Read-only with respect to chains, installs, the paper and other plots/ folders. Writes only into
the folder that holds this script:
  inventory.json      every field, machine-readable
  inventory.md        human-readable chain table + per-chain details
  figure_audit.md     paper figures / numbers -> plot folder -> program -> chains -> status
  data/HASHES_extra   sha256 of chain files not covered by ../bias_coverage_all_lcdm/data/SOURCES
                      (analysis-choice appendix chains, chi2_over_cosmology inputs); written once

sha256 of the 4 scenarios x 5 chains (primary and legacy versions) is taken from
../bias_coverage_all_lcdm/data/SOURCES (hashed in job 65052860, re-verified in job 65106893);
here only size and mtime of every listed file are re-checked against it.

Usage:
  python make_inventory.py --meta   # login node: metadata only (no hashing / line counting of GB files)
  python make_inventory.py          # in a Slurm job (run_inventory.sbatch): full run
"""
import os
import re
import sys
import glob
import json
import time
import hashlib
import datetime
import subprocess
from multiprocessing import Pool

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.dirname(HERE)
BC = os.path.join(PLOTS, 'bias_coverage_all_lcdm')
META = '--meta' in sys.argv
NPROC = int(os.environ.get('SLURM_CPUS_PER_TASK', '4'))
J = '/project/chihway/junzhou'
INSTALLS = {  # name -> (git top of the install repo, Cocoa root)
    'cocoa_approx': (J + '/cocoa_approx', J + '/cocoa_approx/Cocoa'),
    'cocoa_caslake': (J + '/cocoa_caslake', J + '/cocoa_caslake/Cocoa'),
    'Code-comparison/cocoa': (J + '/Code-comparison/cocoa', J + '/Code-comparison/cocoa/Cocoa'),
}
PAPER = J + '/paper-accurate-modeling'
PAPER_SHA = '491e77d74199c6972f9e94ea47350d6869b3e87f'
HASHES_EXTRA = os.path.join(HERE, 'data', 'HASHES_extra')


# ----------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------
def sh(cmd, cwd=None):
    r = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True)
    return r.stdout.strip()


def sha256(path, nbytes=None):
    h = hashlib.sha256()
    left = nbytes
    with open(path, 'rb') as f:
        while True:
            n = 8 << 20 if left is None else min(8 << 20, left)
            if n == 0:
                break
            b = f.read(n)
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def _hash_task(a):
    path, nbytes = a
    return a, sha256(path, nbytes)


def _rows_task(path):
    n = 0
    with open(path, 'rb') as f:
        for line in f:
            if not line.startswith(b'#'):
                n += 1
    return path, n


def stat(path):
    st = os.stat(path)
    return st.st_size, time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(st.st_mtime))


def mtime_dt(path):
    return datetime.datetime.fromtimestamp(os.stat(path).st_mtime).astimezone()


def parse_local(s):
    """'2026-02-03T21:45:33.23' or '2026-02-03 21:45:33' (local, naive) -> aware datetime."""
    s = s.strip().replace('T', ' ')
    for fmt in ('%Y-%m-%d %H:%M:%S.%f', '%Y-%m-%d %H:%M:%S'):
        try:
            return datetime.datetime.strptime(s, fmt).astimezone()   # naive local -> aware, DST-correct
        except ValueError:
            pass
    return None


def iso(dt):
    return dt.strftime('%Y-%m-%d %H:%M') if dt else '-'


def chain_txts(d):
    return sorted([p for p in glob.glob(os.path.join(d, '*.txt')) if re.fullmatch(r'\d+\.txt', os.path.basename(p))],
                  key=lambda p: int(os.path.basename(p)[:-4]))


def install_of(path):
    for name, (top, root) in INSTALLS.items():
        if path.startswith(root + '/'):
            return name
    return None


# ----------------------------------------------------------------------------------------------
# git: HEAD at a given time from the reflog
# ----------------------------------------------------------------------------------------------
_REFLOG = {}


def reflog(repo):
    if repo not in _REFLOG:
        out = sh(f'git -C "{repo}" reflog --date=iso')
        ents = []
        for line in out.splitlines():
            m = re.match(r'^(\w+) HEAD@\{([^}]+)\}: (.*)$', line)
            if m:
                ents.append({'sha': m.group(1), 'date': datetime.datetime.strptime(m.group(2), '%Y-%m-%d %H:%M:%S %z'),
                             'msg': m.group(3), 'line': line})
        _REFLOG[repo] = ents          # newest first
    return _REFLOG[repo]


def repo_info(repo):
    top = sh(f'git -C "{repo}" rev-parse --show-toplevel')
    return {
        'path': repo, 'toplevel': top,
        'origin': sh(f'git -C "{repo}" remote get-url origin'),
        'branch_now': sh(f'git -C "{repo}" rev-parse --abbrev-ref HEAD'),
        'head_now': sh(f'git -C "{repo}" rev-parse HEAD'),
        'head_now_date': sh(f'git -C "{repo}" log -1 --format=%ci HEAD'),
        'dirty_tracked_now': int(sh(f'git -C "{repo}" status --porcelain --untracked-files=no | wc -l') or 0),
        'untracked_now': int(sh(f'git -C "{repo}" status --porcelain | grep -c "^??"') or 0),
    }


def head_at(repo, t0, t1):
    """HEAD of repo at time t0 (run start) from `git reflog --date=iso`, and any HEAD movement in (t0, t1]."""
    ents = reflog(repo)
    info = repo_info(repo)
    out = {'repo': repo, 'origin': info['origin'], 'method': 'git reflog --date=iso (HEAD entries)'}
    if not ents:
        out.update(state='no reflog', confidence='none')
        return out
    oldest = ents[-1]
    before = [e for e in ents if e['date'] <= t0]
    during = [e for e in ents if t0 < e['date'] <= t1]
    out['oldest_reflog_entry'] = oldest['line']
    if not before:
        out.update(state=f'repository did not exist at run start (first reflog entry {oldest["date"]:%Y-%m-%d}: '
                         f'"{oldest["msg"]}"); the code state at run time is not recorded in git',
                   sha=None, confidence='n/a')
        return out
    e = before[0]
    # branch at t0: last checkout before t0, else the branch the repo was created on (undo later renames)
    branch = None
    for x in before:
        m = re.match(r'checkout: moving from \S+ to (\S+)', x['msg'])
        if m:
            branch = m.group(1)
            break
    if branch is None:
        branch = info['branch_now']
        for x in ents:   # newest first: undo renames that happened after t0
            m = re.match(r'Branch: renamed refs/heads/(\S+) to refs/heads/(\S+)', x['msg'])
            if m and x['date'] > t0 and m.group(2) == branch:
                branch = m.group(1)
        if branch == 'HEAD':
            branch = 'detached HEAD'
    full = sh(f'git -C "{repo}" rev-parse {e["sha"]}')
    cdate = sh(f'git -C "{repo}" log -1 --format=%ci {e["sha"]}')
    conf = 'high' if oldest['msg'].startswith(('clone', 'commit (initial)')) else 'medium'
    note = ('reflog complete back to repository creation; ' if conf == 'high' else
            'oldest reflog entry is not the clone/initial commit: older entries may have expired; ')
    note += 'entries pointing at commits that later became unreachable expire after 30 days if git gc ran'
    out.update(state='ok', sha=full, commit_date=cdate, branch=branch, evidence=e['line'], confidence=conf,
               note=note, moved_during_run=[x['line'] for x in during])
    if during:
        out['confidence'] = 'medium'
    return out


# ----------------------------------------------------------------------------------------------
# CosmoLike core in use at run time (gitignored in the installs: inferred from folder dates)
# ----------------------------------------------------------------------------------------------
def newest_src(d):
    best = None
    for p in glob.glob(os.path.join(d, '**', '*.[ch]*'), recursive=True):
        if '/.git/' in p or not re.search(r'\.(c|h|cpp|hpp)$', p):
            continue
        m = mtime_dt(p)
        if best is None or m > best[0]:
            best = (m, p)
    return best


def core_state(install, t0, t1=None, job_starts=()):
    root = INSTALLS[install][1]
    code = os.path.join(root, 'external_modules', 'code')
    cur = os.path.join(code, 'cosmolike_core')
    leg = os.path.join(code, 'cosmolike_core_legacy')
    link = os.path.join(code, 'cosmolike')
    cur_m = mtime_dt(cur)
    base = {'current_core': cur, 'current_core_dir_mtime': iso(cur_m),
            'cosmolike_symlink': (f'{link} -> {os.readlink(link)}' if os.path.islink(link) else
                                  link if os.path.exists(link) else f'{link} (does not exist)'),
            'cosmolike_symlink_mtime': iso(datetime.datetime.fromtimestamp(os.lstat(link).st_mtime).astimezone())
            if os.path.lexists(link) else '-'}
    if install == 'Code-comparison/cocoa':
        base.update(state='cosmolike_core is a normal folder inside the junzhou502/cocoa repo since commit b3a22b5 '
                          '(2026-03-03): its committed state is the install HEAD at run time (see install row); '
                          'uncommitted edits at run time are not recoverable', confidence='high (committed part)')
        return base
    ignored = sh(f'git -C "{INSTALLS[install][0]}" check-ignore -v "{cur}/cosmolike/cosmo2D.c"')
    base['gitignore'] = ignored
    if t1 and t0 < cur_m <= t1:
        late = [iso(j) for j in job_starts if j and j > cur_m]
        base['replaced_during_run'] = (f'the core folder was replaced ({iso(cur_m)}) while this chain was running; '
                                       f'jobs of this run started after it: {late or "none"} (a job loads the '
                                       f'compiled interface .so at start; whether it was rebuilt is not recorded)')
    if t0 >= cur_m:
        ns = newest_src(cur)
        base.update(state=f'cosmolike_core (copy dated {iso(cur_m)}, not a git repo; newest source file '
                          f'{iso(ns[0])} {os.path.relpath(ns[1], code)})', confidence='medium (folder dates)')
        if ns and ns[0] > t0:
            base['state'] += '; a source file was modified after run start'
        return base
    if os.path.isdir(leg):
        h = head_at(leg, t0, t0)
        dirty = sh(f'git -C "{leg}" status --porcelain --untracked-files=no').splitlines()
        after = []
        for l in dirty:
            p = os.path.join(leg, l[3:])
            if os.path.exists(p):
                after.append(f'{l[3:]} (mtime {iso(mtime_dt(p))}{", AFTER run start" if mtime_dt(p) > t0 else ""})')
        base.update(state=f'probably cosmolike_core_legacy (the folder in use before cosmolike_core was created on '
                          f'{iso(cur_m)}): git {h.get("origin")} HEAD {str(h.get("sha"))[:10]} '
                          f'({h.get("commit_date")}), plus uncommitted edits: {len(dirty)} tracked files modified now',
                    legacy_head=h, legacy_dirty_now=after,
                    confidence='medium (inferred from folder dates; which folder the cosmolike symlink/dir pointed '
                               'to at run time is not recorded)')
        if abs((t0 - cur_m).total_seconds()) < 3 * 86400 or base.get('replaced_during_run'):
            base['confidence'] = 'low (core replaced during, or within 3 days of the start of, this run)'
        return base
    if base.get('replaced_during_run'):
        base['state_note'] = base['replaced_during_run']
    base.update(state=f'not recoverable: the core in use at run start was replaced by cosmolike_core (folder dated '
                      f'{iso(cur_m)}); no copy or git history of the earlier core exists in this install '
                      f'(external_modules/code/cosmolike* is gitignored)', confidence='none')
    return base


# ----------------------------------------------------------------------------------------------
# chain folder metadata
# ----------------------------------------------------------------------------------------------
def read_checkpoint(d):
    p = os.path.join(d, '.checkpoint')
    if not os.path.exists(p):
        return {}
    y = yaml.safe_load(open(p)) or {}
    return (y.get('sampler') or {}).get('mcmc') or {}


def read_progress(d):
    p = os.path.join(d, '.progress')
    if not os.path.exists(p):
        return {}
    rows = [l.split() for l in open(p) if l.strip() and not l.startswith('#')]
    if not rows:
        return {}
    f, l = rows[0], rows[-1]
    return {'n_checkpoints': len(rows), 'first_N': int(float(f[0])), 'first_time': f[1][:19],
            'last_N': int(float(l[0])), 'last_time': l[1][:19], 'last_acceptance': float(l[2]),
            'last_Rminus1': float(l[3]), 'last_Rminus1_cl': l[4]}


def flat(d, prefix=''):
    out = {}
    for k, v in (d or {}).items():
        key = f'{prefix}{k}'
        if isinstance(v, dict):
            out.update(flat(v, key + '.'))
        else:
            out[key] = v
    return out


def read_config(d):
    out = {}
    for fn in ('input.yaml', 'updated.yaml'):
        p = os.path.join(d, fn)
        if not os.path.exists(p):
            continue
        y = yaml.safe_load(open(p))
        lk = y.get('likelihood') or {}
        name = [k for k in lk if not k.startswith('one')][0] if lk else None
        L = lk.get(name) or {}
        camb = ((y.get('theory') or {}).get('camb') or {})
        mc = ((y.get('sampler') or {}).get('mcmc') or {})
        sw = {k: L.get(k) for k in ('adopt_limber_gg', 'adopt_limber_gs', 'adopt_nolimber_gg', 'lmax_nolimber',
                                    'implement_bin_average', 'adopt_RSD_gg', 'adopt_RSD_gs', 'non_linear_emul',
                                    'IA_model', 'NCell_interpolation', 'Na_interpolation') if k in L}
        out[fn] = {'likelihood': name, 'path': L.get('path'), 'data_file': L.get('data_file'), 'switches': sw,
                   'camb_halofit_version': (camb.get('extra_args') or {}).get('halofit_version'),
                   'Rminus1_stop': mc.get('Rminus1_stop'), 'Rminus1_cl_stop': mc.get('Rminus1_cl_stop'),
                   'covmat': mc.get('covmat'), 'evaluate': 'evaluate' in (y.get('sampler') or {}),
                   'sha256': sha256(p)}
        if fn == 'updated.yaml':
            out[fn]['cobaya_version'] = (y.get('sampler') or {}).get('mcmc', {}).get('version') if mc else None
            out[fn]['camb_version'] = camb.get('version')
    return out


def dataset_files(install, cfg, t0, t1=None):
    """The likelihood's .dataset and every file it references, with sha256 now and mtime vs run start."""
    c = cfg.get('updated.yaml') or cfg.get('input.yaml') or {}
    if not c.get('data_file') or not c.get('path'):
        return []
    root = INSTALLS[install][1]
    ddir = os.path.normpath(os.path.join(root, c['path']))
    ds = os.path.join(ddir, c['data_file'])
    files = [('dataset', ds)]
    if os.path.exists(ds):
        for line in open(ds):
            m = re.match(r'\s*(\w+)\s*=\s*(\S+)', line)
            if m and m.group(1).endswith('_file'):
                files.append((m.group(1), os.path.join(ddir, m.group(2))))
    out = []
    for key, p in files:
        rec = {'key': key, 'path': p, 'exists': os.path.exists(p)}
        if rec['exists']:
            size, mt = stat(p)
            rec.update(size=size, mtime=mt, sha256=sha256(p) if (not META or size < 50e6) else 'not hashed in --meta',
                       modified_after_run_start=mtime_dt(p) > t0,
                       modified_during_run=bool(t1 and t0 < mtime_dt(p) <= t1))
            # what else is known about the content: the project repo's committed version, and *_legacy siblings
            proj = os.path.dirname(ddir)
            if os.path.isdir(os.path.join(proj, '.git')) and rec['modified_after_run_start']:
                rel = os.path.relpath(p, proj)
                blob = subprocess.run(f'git -C "{proj}" show HEAD:"{rel}"', shell=True, capture_output=True).stdout
                if blob:
                    rec['git_head_sha256'] = hashlib.sha256(blob).hexdigest()
                    rec['git_head_date'] = sh(f'git -C "{proj}" log -1 --format=%ci HEAD -- "{rel}"')
                    rec['equals_git_head'] = rec['git_head_sha256'] == rec['sha256']
            if rec['modified_after_run_start']:
                stem = os.path.basename(p).split('.')[0]
                sib = [q for q in glob.glob(os.path.join(ddir, stem + '*legacy*')) if os.path.isfile(q)]
                rec['legacy_siblings'] = [{'path': q, 'sha256': sha256(q), 'mtime': stat(q)[1]} for q in sib]
        out.append(rec)
    return out


LOG_RE = {
    'host': re.compile(r'Running on host:\s*(\S+)'),
    'start': re.compile(r'Start time:\s*([\d-]+ [\d:]+)'),
    'jobid': re.compile(r'Slurm job ID is (\d+)'),
}


def parse_log(p):
    rec = {'log': p, 'mtime': stat(p)[1]}
    first_prog = last_prog = None
    mode = None
    conv = False
    cobaya_out = False
    with open(p, errors='replace') as f:
        for i, line in enumerate(f):
            for k, rx in LOG_RE.items():
                if k not in rec:
                    m = rx.search(line)
                    if m:
                        rec[k] = m.group(1)
            if 'Output to be read-from/written-into' in line:
                cobaya_out = True
            if mode is None:
                if "'force' was requested" in line:
                    mode = 'force (-f): previous products deleted'
                elif "Let's try to resume" in line:
                    mode = 'resume (-r)'
            if 'The run has converged' in line:
                conv = True
                rec['converged_line'] = i + 1
            m = re.search(r'Progress @ ([\d-]+ [\d:]+)', line)
            if m:
                if first_prog is None:
                    first_prog = m.group(1)
                last_prog = m.group(1)
    rec['mode'] = mode or ('new start (no existing products)' if cobaya_out else
                           'no cobaya output (job failed before sampling)')
    rec['converged_in_log'] = conv
    rec['first_progress'] = first_prog
    rec['last_progress'] = last_prog
    if 'jobid' not in rec:
        m = re.search(r'_(\d{6,})\.out$', p)
        if m:
            rec['jobid'] = m.group(1)
    return rec


_SACCT = {}


def sacct(ids):
    ids = [i for i in ids if i and i not in _SACCT]
    if ids:
        out = sh('sacct -X -P -n -j ' + ','.join(ids) +
                 ' --format=JobID,Partition,Account,NodeList,Start,End,State,ExitCode,Elapsed')
        for line in out.splitlines():
            f = line.split('|')
            if len(f) >= 9:
                _SACCT[f[0]] = dict(zip(['jobid', 'partition', 'account', 'node', 'start', 'end', 'state', 'exit',
                                         'elapsed'], f))
    return _SACCT


_NODEFEAT = {}


def node_features(node):
    if node and node not in _NODEFEAT:
        _NODEFEAT[node] = sh(f"sinfo -h -N -n {node} -o '%f' | sort -u | head -1")
    return _NODEFEAT.get(node, '')


def logs_for(orig, prog):
    """sbatch logs of this chain name; assign those whose job time span overlaps this version's .progress window."""
    proj = orig.split('/chains/')[0]
    name = re.sub(r'_legacy.*$', '', os.path.basename(orig))
    sdir = os.path.join(proj, 'sbatch', name)
    logs = [parse_log(p) for p in sorted(glob.glob(os.path.join(sdir, '*.out')))]
    S = sacct([l.get('jobid') for l in logs])
    t_first = parse_local(prog['first_time']) if prog else None
    t_last = parse_local(prog['last_time']) if prog else None
    for l in logs:
        s = S.get(l.get('jobid') or '', {})
        l['sacct'] = s
        if s.get('node'):
            l['node_features'] = node_features(s['node'])
        js = parse_local(s['start']) if s.get('start') and s['start'] != 'Unknown' else (
            parse_local(l['start']) if l.get('start') else None)
        je = parse_local(s['end']) if s.get('end') and s['end'] not in ('Unknown', 'None') else (
            parse_local(l['last_progress']) if l.get('last_progress') else None)
        l['job_start'], l['job_end'] = iso(js), iso(je)
        l['_js'], l['_je'] = js, je
        l['this_version'] = False
    # the run = the last force/new-start job that began before the first .progress entry, and every job after
    # it up to the last .progress entry; if no such job survives, the jobs overlapping the .progress window
    five = datetime.timedelta(minutes=5)
    start_recorded = False
    if t_first:
        cands = sorted([l for l in logs if l['_js'] and l['_js'] <= t_last + five], key=lambda l: l['_js'])
        starters = [l for l in cands if l['mode'].startswith(('force', 'new start')) and l['_js'] <= t_first + five]
        if starters:
            s0 = starters[-1]
            start_recorded = True
            for l in cands:
                l['this_version'] = l['_js'] >= s0['_js']
        else:
            for l in cands:
                l['this_version'] = bool(l['_je'] and l['_je'] >= t_first - five)
    for l in logs:
        l.pop('_js'), l.pop('_je')
    return sdir, logs, start_recorded


# ----------------------------------------------------------------------------------------------
# chain list
# ----------------------------------------------------------------------------------------------
BCR = json.load(open(os.path.join(BC, 'results.json')))
SRC_ROWS = [l.rstrip('\n').split('\t') for l in open(os.path.join(BC, 'data', 'SOURCES')) if not l.startswith('#')][1:]
SCEN_LABEL = {'roman_real': 'Roman-Real', 'roman_fourier': 'Roman-Harmonic', 'lsst_real': 'Rubin-Real',
              'lsst_fourier': 'Rubin-Harmonic'}
CH_LABEL = {'baseline': 'Baseline', 'limber': 'Limber', 'noRSD': 'noRSD', 'hmcode20': 'HMCode',
            'limber_noRSD_hmcode20': 'Limber+noRSD+HMCode'}
AC_NAMES = ['roman_lcdm_baseline_mcmc', 'roman_les_lcdm_baseline_mcmc', 'roman_tim_lcdm_baseline_mcmc',
            'roman_lcdm_SRDmask_mcmc', 'roman_les_lcdm_SRDmask_mcmc', 'roman_tim_SRDlike_lcdm_baseline_mcmc']
AC_LABEL = {'roman_lcdm_baseline_mcmc': 'LSST x DES-like (= paper baseline)', 'roman_les_lcdm_baseline_mcmc':
            'LES x DES-like', 'roman_tim_lcdm_baseline_mcmc': 'E21 x DES-like', 'roman_lcdm_SRDmask_mcmc':
            'LSST x SRD-like', 'roman_les_lcdm_SRDmask_mcmc': 'LES x SRD-like',
            'roman_tim_SRDlike_lcdm_baseline_mcmc': 'E21 x SRD-like'}
MULTIEVAL = J + '/Code-comparison/cocoa/Cocoa/projects/roman_real/chains/roman_setup4_multievaluate'


def chain_list():
    rows = []
    for primary in (True, False):
        for scen in ['roman_real', 'roman_fourier', 'lsst_real', 'lsst_fourier']:
            for ch in ['baseline', 'limber', 'noRSD', 'hmcode20', 'limber_noRSD_hmcode20']:
                for orig, v in BCR['sources'][scen][ch].items():
                    if v['primary'] != primary:
                        continue
                    rows.append({'name': os.path.basename(orig), 'scenario': SCEN_LABEL[scen], 'setup': CH_LABEL[ch],
                                 'scen_key': scen, 'chain_key': ch, 'original': orig,
                                 'role': ('baseline' if ch == 'baseline' else 'approximation') if primary
                                 else 'legacy (superseded Feb-2026 version; not used by the paper)',
                                 'primary': primary, 'group': 'primary' if primary else 'legacy',
                                 'copies_bc': v['copies'], 'rows_bc': BCR['convergence'][scen][ch][orig].get('rows_raw_total')})
    for n in AC_NAMES:
        rows.append({'name': n, 'scenario': 'Roman-Real (appendix: scale cuts x lens sample)', 'setup': AC_LABEL[n],
                     'original': None, 'role': 'other (analysis-choice appendix figure)', 'primary': False,
                     'group': 'analysis_choice', 'copy_ac': os.path.join(PLOTS, 'analysis_choice', 'data', n)})
    rows.append({'name': os.path.basename(MULTIEVAL), 'scenario': 'Roman-Real code comparison (Setup4)',
                 'setup': '10000-point cobaya evaluate (not MCMC)', 'original': MULTIEVAL,
                 'role': 'other (not an MCMC chain: cosmologies for the chi2_over_cosmology figure)', 'primary': False,
                 'group': 'other'})
    return rows


# ----------------------------------------------------------------------------------------------
# hashes for chains not in SOURCES (written once to data/HASHES_extra)
# ----------------------------------------------------------------------------------------------
def extra_files():
    """(copy, original-candidate) file pairs for the analysis-choice and chi2_over_cosmology inputs."""
    files = []
    for n in AC_NAMES:
        c = os.path.join(PLOTS, 'analysis_choice', 'data', n)
        files += [p for p in glob.glob(os.path.join(c, '*')) + glob.glob(os.path.join(c, '.[cp]*')) if os.path.isfile(p)]
        for inst in ('cocoa_approx', 'cocoa_caslake'):
            o = os.path.join(INSTALLS[inst][1], 'projects', 'roman_real', 'chains', n)
            if os.path.isdir(o):
                files += [p for p in glob.glob(os.path.join(o, '*')) + glob.glob(os.path.join(o, '.[cp]*'))
                          if os.path.isfile(p)]
    for fn in ('1.txt', 'chis.txt'):
        files += [os.path.join(PLOTS, 'chi2_over_cosmology', 'data', fn),
                  os.path.join(PLOTS, 'chi2_over_cosmology', 'data', 'legacy', fn)]
        for s in (1, 3, 4):
            files.append(MULTIEVAL.replace('setup4', f'setup{s}') + '/' + fn)
    return sorted(set(f for f in files if os.path.isfile(f)))


def load_or_make_hashes():
    if os.path.exists(HASHES_EXTRA):
        H = {}
        for line in open(HASHES_EXTRA):
            if line.startswith('#'):
                continue
            f = line.rstrip('\n').split('\t')
            H[f[0]] = {'sha256': f[1], 'size': int(f[2]), 'mtime': f[3], 'rows': None if f[4] == '-' else int(f[4])}
        return H, 'read'
    if META:
        return {}, 'not hashed (--meta)'
    files = extra_files()
    txts = [p for p in files if re.fullmatch(r'\d+\.txt', os.path.basename(p)) and '/chi2_over_cosmology/' not in p
            and 'multievaluate' not in p]
    t0 = time.time()
    with Pool(NPROC) as pool:
        HH = dict((a[0], h) for a, h in pool.map(_hash_task, [(p, None) for p in files], chunksize=1))
        R = dict(pool.map(_rows_task, txts, chunksize=1))
    print(f'hashed {len(files)} files and counted rows of {len(txts)} in {time.time() - t0:.0f} s', flush=True)
    os.makedirs(os.path.dirname(HASHES_EXTRA), exist_ok=True)
    with open(HASHES_EXTRA, 'x') as f:
        f.write(f'# make_inventory.py, {time.strftime("%Y-%m-%d %H:%M:%S")}, job {os.environ.get("SLURM_JOB_ID", "-")}\n')
        f.write('# path\tsha256\tsize\tmtime\trows(non-comment lines, chain .txt only)\n')
        for p in files:
            size, mt = stat(p)
            f.write(f'{p}\t{HH[p]}\t{size}\t{mt}\t{R.get(p, "-")}\n')
    return load_or_make_hashes()[0], 'computed'


def prefix_check(copy, orig):
    """Is copy a byte prefix of orig (a snapshot of a chain that kept running)?"""
    cs, os_ = os.path.getsize(copy), os.path.getsize(orig)
    if cs > os_:
        return False
    return sha256(orig, cs) == sha256(copy)


# ----------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------
def main():
    t_start = time.time()
    H, hash_state = load_or_make_hashes()
    print('extra hashes:', hash_state, len(H), flush=True)

    # SOURCES: re-check size/mtime of every listed file (copies and originals)
    src_bad = []
    for r in SRC_ROWS:
        if r[0] != '-':
            p = os.path.join(PLOTS, r[0], r[1])
            if not os.path.exists(p) or stat(p) != (int(r[3]), r[4]):
                src_bad.append(p)
        if r[5] != '-':
            if not os.path.exists(r[5]) or stat(r[5]) != (int(r[7]), r[8]):
                src_bad.append(r[5])
    print(f'SOURCES: {len(SRC_ROWS)} rows, size/mtime changed or missing: {len(src_bad)}', flush=True)

    chains = chain_list()
    for c in chains:
        # ---- locate original and copies --------------------------------------------------------
        if c['group'] in ('primary', 'legacy'):
            od = c['original']
            cp = {}
            for r in SRC_ROWS:
                if r[0] != '-' and r[5] != '-' and os.path.dirname(r[5]) == od:
                    cp.setdefault(r[0], []).append(r[9].startswith('identical'))
            c['copies'] = [{'copy': k, 'n_files': len(v), 'byte_identical': all(v), 'evidence': 'SOURCES sha256'}
                           for k, v in sorted(cp.items())]
            c['orig_files_sha256'] = {os.path.basename(r[5]): r[6] for r in SRC_ROWS if r[5] != '-' and
                                      os.path.dirname(r[5]) == od}
            c['rows'] = c.pop('rows_bc')
            c['rows_evidence'] = '../bias_coverage_all_lcdm/results.json convergence.rows_raw_total (job 65106893)'
        elif c['group'] == 'analysis_choice':
            cdir = c['copy_ac']
            cands = [os.path.join(INSTALLS[i][1], 'projects', 'roman_real', 'chains', c['name'])
                     for i in ('cocoa_approx', 'cocoa_caslake')]
            cands = [d for d in cands if os.path.isdir(d)]
            cmp = []
            for od in cands:
                files = {}
                for p in sorted(glob.glob(os.path.join(cdir, '*')) + glob.glob(os.path.join(cdir, '.[cp]*'))):
                    fn = os.path.basename(p)
                    o = os.path.join(od, fn)
                    rec = {'file': fn, 'copy_size': os.path.getsize(p),
                           'orig_size': os.path.getsize(o) if os.path.exists(o) else None}
                    if p in H and o in H:
                        rec['identical'] = H[p]['sha256'] == H[o]['sha256']
                        if not rec['identical'] and re.fullmatch(r'\d+\.txt', fn) and not META:
                            rec['copy_is_byte_prefix_of_original'] = prefix_check(p, o)
                        rec['copy_rows'], rec['orig_rows'] = H[p]['rows'], H[o]['rows']
                    files[fn] = rec
                txt = [v for k, v in files.items() if re.fullmatch(r'\d+\.txt', k)]
                same_size = all(v['copy_size'] == v['orig_size'] for v in files.values())
                cmp.append({'original': od, 'files': files, 'same_size_all': same_size,
                            'identical_all': all(v.get('identical') for v in files.values()) if H else None,
                            'txt_prefix_all': all(v.get('identical') or v.get('copy_is_byte_prefix_of_original')
                                                  for v in txt) if H and not META else None})
            c['copy_vs_candidates'] = cmp
            # original = the install folder the copy came from: identical, else byte-prefix, else same size;
            # among several such folders, the one whose sbatch logs cover the run (the others are later copies),
            # else the one with the oldest chain files
            for x in cmp:
                x['n_logs_this_version'] = sum(l['this_version'] for l in logs_for(x['original'],
                                                                                   read_progress(x['original']))[1])
                x['txt_mtime'] = min(os.stat(p).st_mtime for p in chain_txts(x['original']))
            pick = ([x for x in cmp if x['identical_all']] or [x for x in cmp if x['txt_prefix_all']] or
                    [x for x in cmp if x['same_size_all']] or cmp)
            pick = sorted(pick, key=lambda x: (-x['n_logs_this_version'], x['txt_mtime']))
            c['original'] = pick[0]['original'] if pick else None
            c['other_identical_folders'] = [x['original'] for x in cmp if x['identical_all'] and
                                            x['original'] != c['original']]
            p0 = pick[0] if pick else {}
            kind = ('byte-identical' if p0.get('identical_all') else
                    'PRE-FINAL SNAPSHOT (each chain .txt is a byte prefix of the final original)'
                    if p0.get('txt_prefix_all') else 'differs' if H else 'not hashed')
            c['copies'] = [{'copy': os.path.relpath(cdir, PLOTS), 'n_files': len(p0.get('files', {})),
                            'byte_identical': bool(p0.get('identical_all')), 'relation': kind,
                            'evidence': 'data/HASHES_extra sha256 (+ prefix sha256)'}]
            ck = read_checkpoint(cdir)
            pg = read_progress(cdir)
            c['copy_checkpoint'] = ck
            c['copy_progress'] = pg
            c['copy_rows'] = sum(v.get('copy_rows') or 0 for k, v in p0.get('files', {}).items()
                                 if re.fullmatch(r'\d+\.txt', k)) if H else None
            c['rows'] = sum(v.get('orig_rows') or 0 for k, v in p0.get('files', {}).items()
                            if re.fullmatch(r'\d+\.txt', k)) if H else None
            c['rows_evidence'] = 'data/HASHES_extra (non-comment lines)'
        else:   # multievaluate
            cps = []
            for fn in ('1.txt', 'chis.txt'):
                cpf = os.path.join(PLOTS, 'chi2_over_cosmology', 'data', fn)
                of = os.path.join(c['original'], fn)
                ident = (H[cpf]['sha256'] == H[of]['sha256']) if (cpf in H and of in H) else None
                cps.append({'copy': os.path.relpath(cpf, PLOTS), 'n_files': 1, 'byte_identical': ident,
                            'evidence': 'data/HASHES_extra sha256'})
            c['copies'] = cps
            c['rows'] = None
        od = c['original']
        c['install'] = install_of(od) if od else None
        c['project'] = od.split('/projects/')[1].split('/')[0] if od else None
        # ---- convergence ------------------------------------------------------------------------
        c['checkpoint'] = read_checkpoint(od)
        c['progress'] = read_progress(od)
        c['n_chain_files'] = len(chain_txts(od))
        c['rows_eq_progress_N'] = (c['rows'] == c['progress'].get('last_N')) if c.get('rows') and c['progress'] else None
        # ---- config -------------------------------------------------------------------------------
        c['config'] = read_config(od)
        # ---- run dates and logs ---------------------------------------------------------------------
        if c['group'] == 'other':
            m1 = mtime_dt(os.path.join(od, 'input.yaml'))
            m2 = mtime_dt(os.path.join(od, '1.txt'))
            c['run'] = {'start': iso(m1), 'end': iso(m2), 'evidence': 'mtime of input.yaml (written at start) and '
                        '1.txt (last write); no .progress for an evaluate', 'logs': []}
            sdir = os.path.join(od.split('/chains/')[0], 'sbatch')
            c['run']['sbatch_candidates'] = sorted(glob.glob(os.path.join(sdir, '*setup4*')))
            t0, t1 = m1, m2
        else:
            sdir, logs, start_recorded = logs_for(od, c['progress'])
            mine = [l for l in logs if l['this_version']]
            t_first = parse_local(c['progress']['first_time'])
            t_last = parse_local(c['progress']['last_time'])
            starts = [parse_local(l['job_start'].replace(' ', 'T') + ':00') for l in mine if l['job_start'] != '-']
            t0 = min(starts + [t_first]) if starts else t_first
            t1 = t_last
            c['run'] = {'start': iso(t0), 'end': iso(t1), 'start_recorded': start_recorded,
                        'progress_first': c['progress']['first_time'],
                        'progress_last': c['progress']['last_time'], 'sbatch_dir': sdir,
                        'evidence': ('start = start of the last -f / new-start job before the first .progress entry'
                                     if start_recorded else
                                     'START NOT RECORDED: no -f / new-start log of this run survives; the date shown is '
                                     'the earliest of the surviving overlapping jobs and the first .progress entry (an '
                                     'upper bound on the true start)') + '; end = last .progress timestamp',
                        'jobs': [{k: l.get(k) for k in ('jobid', 'mode', 'job_start', 'job_end', 'host', 'node_features',
                                                       'converged_in_log', 'log')} | {'sacct': l['sacct']}
                                 for l in mine],
                        'other_logs_in_dir': [f"{l.get('jobid')} {l['job_start']}..{l['job_end']} {l['mode']}"
                                              for l in logs if not l['this_version']],
                        'n_force_restarts': sum(l['mode'].startswith('force') for l in mine),
                        'n_resumes': sum(l['mode'].startswith('resume') for l in mine)}
            if start_recorded and mine and mine[0]['job_end'] != '-' and \
                    parse_local(mine[0]['job_end'] + ':00') < t_first - datetime.timedelta(minutes=5):
                c['run']['progress_note'] = (f"the first .progress entry ({c['progress']['first_time']}, N="
                                             f"{c['progress']['first_N']}) is later than the end of the starting job "
                                             f"{mine[0]['jobid']} ({mine[0]['job_end']}): .progress was restarted while "
                                             f"the chain files kept their earlier rows (rows = final N)")
            if not mine:
                c['run']['note'] = ('no sbatch log of this version survives (logs in the folder belong to another '
                                    'version or were overwritten); dates from .progress only')
            sb = glob.glob(os.path.join(sdir, '*.sbatch'))
            c['run']['sbatch_script_now'] = sb[0] if sb else None
            if sb:
                cmd = [l.strip() for l in open(sb[0]) if 'cobaya-run' in l]
                c['run']['cobaya_run_line_now'] = cmd[0] if cmd else None
        # ---- data files ---------------------------------------------------------------------------
        c['data_files'] = dataset_files(c['install'], c['config'], t0, t1)
        # ---- git state at run time ---------------------------------------------------------------
        top = INSTALLS[c['install']][0]
        proj_dir = od.split('/chains/')[0]
        c['git_at_run'] = {'install_repo': head_at(top, t0, t1)}
        if os.path.isdir(os.path.join(proj_dir, '.git')):
            c['git_at_run']['project_repo'] = head_at(proj_dir, t0, t1)
        else:
            c['git_at_run']['project_repo'] = {'repo': proj_dir, 'state': 'project folder is part of the install repo',
                                               'confidence': 'see install_repo'}
        js = [parse_local(j['job_start'] + ':00') for j in c['run'].get('jobs', []) if j.get('job_start', '-') != '-']
        c['git_at_run']['cosmolike_core'] = core_state(c['install'], t0, t1, js)
        so = sorted(glob.glob(os.path.join(proj_dir, 'interface', '*.so')))
        c['interface_so_now'] = [{'so': p, 'mtime': stat(p)[1], 'compiled_after_run_start': mtime_dt(p) > t0}
                                 for p in so]
        c['dirty_now'] = {k: repo_info(v)['dirty_tracked_now'] for k, v in
                          [('install_repo', top)] + ([('project_repo', proj_dir)] if
                                                     os.path.isdir(os.path.join(proj_dir, '.git')) else [])}
        c['same_name_folders_elsewhere'] = [
            d for d in (os.path.join(INSTALLS[i][1], 'projects', c['project'], 'chains', c['name']) for i in INSTALLS)
            if os.path.isdir(d) and d != od] if c['project'] else []
        print(f"{c['group']:16s} {c['name']:48s} {c['install']:22s} {c['run']['start']} .. {c['run']['end']}",
              flush=True)

    figs, nums, unused, fig_val = figure_audit(chains)
    val = validation(chains, src_bad, figs, fig_val)
    res = {'task': 'chain-inventory-paper-20261214', 'generated': time.strftime('%Y-%m-%d %H:%M:%S'),
           'job': os.environ.get('SLURM_JOB_ID', '-'), 'mode': 'meta' if META else 'full',
           'paper_head': sh(f'git -C {PAPER} rev-parse HEAD'), 'extra_hashes': hash_state,
           'chains': chains, 'figures': figs, 'numbers': nums, 'plot_folders_not_used_by_paper': unused,
           'validation': val}
    suffix = '_meta' if META else ''
    with open(os.path.join(HERE, f'inventory{suffix}.json'), 'w') as f:
        json.dump(res, f, indent=1, default=str)
    write_md(res, os.path.join(HERE, f'inventory{suffix}.md'))
    write_audit(res, os.path.join(HERE, f'figure_audit{suffix}.md'))
    print(f'done in {time.time() - t_start:.0f} s')
    ok = all(v is True for k, v in val.items() if k.startswith('ok_'))
    print('VALIDATION:', json.dumps({k: v for k, v in val.items() if k.startswith('ok_')}))
    print('INVENTORY_RESULT:', 'OK' if ok else 'FAILED')
    return 0 if ok else 1


# ----------------------------------------------------------------------------------------------
# figure / number audit (paper main.tex @ 491e77d); mapping found by reading the notebooks,
# verified here where it can be checked mechanically (PDF sha256, chain-folder versions)
# ----------------------------------------------------------------------------------------------
def copydir_version(rel, chains):
    """plots-relative chain folder -> (chain name, original, role/group, byte-identical, relation)."""
    for c in chains:
        for cp in c.get('copies', []):
            if os.path.normpath(cp['copy']) == os.path.normpath(rel):
                return {'copy': rel, 'name': c['name'], 'original': c['original'], 'group': c['group'],
                        'role': c['role'], 'byte_identical': cp['byte_identical'],
                        'relation': cp.get('relation', 'byte-identical' if cp['byte_identical'] else 'differs'),
                        'converged_copy': (c.get('copy_checkpoint') or c['checkpoint']).get('converged')}
    return {'copy': rel, 'name': os.path.basename(rel), 'original': None, 'group': 'unknown',
            'role': 'not inventoried', 'byte_identical': None, 'relation': 'not inventoried'}


FIGS = [  # tex line, pic, plots folder, file in folder, program/cell, chain dirs read (plots-relative) or None
    (251, 'nofz.pdf', 'nofz', 'nofz.pdf', 'plot.ipynb cell 1 (savefig ./nofz.pdf)', None,
     'reads n(z) files from cocoa_approx lsst_real/roman_real data/'),
    (442, 'Code_comparison_roman_real.pdf', 'Code-comparison', 'Code_comparison_roman_real.pdf',
     'plot.ipynb cell 2 (savefig)', None, 'reads COCOA/CCL model vectors in Code-comparison/data/roman_real'),
    (488, 'chi2_over_cosmology.pdf', 'chi2_over_cosmology', 'chi2_over_cosmology.pdf',
     'ccl_compare_plot.ipynb cell 1 (saves chi2_over_cosmology_.pdf; renamed by hand)',
     ['chi2_over_cosmology/data/1.txt', 'chi2_over_cosmology/data/chis.txt'],
     'reads the cosmologies of a 10000-point cobaya evaluate (not an MCMC chain) and the CCL-vs-COCOA chi2 file; '
     'plots chis.txt column 14 = masked 3x2pt Delta chi2 (ccl_compare_setup4_multievaluate.py L209-230; the '
     '17-name header in chis.txt is stale, the rows have 15 columns)'),
    (532, '3x2pt_dv_comparison_roman_real.pdf', 'dv_comparison_roman_real', '3x2pt_dv_comparison_roman_real.pdf',
     'plot.ipynb cell 7 (savefig)', None, 'model vectors only'),
    (533, '3x2pt_dv_comparison_roman_fourier.pdf', 'dv_comparison_roman_fourier',
     '3x2pt_dv_comparison_roman_fourier.pdf', 'plot.ipynb cell 3 (savefig)', None,
     'model vectors only; the plots/ PDF differs from pic/ only in /CreationDate (6 bytes): same figure re-saved '
     '2026-05-15 vs 2026-05-04'),
    (540, '3x2pt_dv_comparison_lsst_real.pdf', 'dv_comparison_lsst_real', '3x2pt_dv_comparison_lsst_real.pdf',
     'plot.ipynb cell 7 (savefig)', None, 'model vectors only'),
    (541, '3x2pt_dv_comparison_lsst_fourier.pdf', 'dv_comparison_lsst_fourier', '3x2pt_dv_comparison_lsst_fourier.pdf',
     'plot.ipynb cell 3 (savefig)', None, 'model vectors only'),
    (599, 'approximation_contour_roman_real_fourier_lcdm.pdf', 'contours_roman_real_fourier_lcdm',
     'approximation_contour_roman_real_fourier_lcdm.pdf',
     'plot.ipynb cell 1 (loadMCSamples, ignore_rows 0.2) + cell 2 (g.export)',
     [f'contours_roman_real_fourier_lcdm/data/{s}/roman_lcdm_{c}_mcmc' for s in ('real', 'fourier')
      for c in ('baseline', 'limber', 'noRSD', 'hmcode20', 'limber_noRSD_hmcode20')], ''),
    (610, 'approximation_contour_lsst_real_fourier_lcdm.pdf', 'contours_lsst_real_fourier_lcdm',
     'approximation_contour_lsst_real_fourier_lcdm.pdf',
     'plot.ipynb cell 1 (loadMCSamples, ignore_rows 0.2) + cell 2 (g.export)',
     [f'contours_lsst_real_fourier_lcdm/data/{s}/lsst_lcdm_{c}_mcmc' for s in ('real', 'fourier')
      for c in ('baseline', 'limber', 'noRSD', 'hmcode20', 'limber_noRSD_hmcode20')], ''),
    (700, '4nofz.pdf', 'nofz_4', '4nofz.pdf', 'plot.ipynb cell 1 (savefig)', None, 'n(z) files in nofz_4/data'),
    (761, 'analysis_choice_FoM.pdf', 'analysis_choice', 'pic/analysis_choice_FoM.pdf',
     'plot.ipynb cell 2 (loadMCSamples, ignore_rows 0.2) + cell 4 (savefig pic/analysis_choice_FoM.pdf)',
     [f'analysis_choice/data/{n}' for n in AC_NAMES], ''),
]

NUMS = [  # tex lines, quantity, paper values, folder, program/cell, chain dirs, check in bias_coverage
    ('584-589, 622, 624, 626, 631', 'Bias significance (Om,S8), Table II + text, Roman-Real',
     '0.73 0.70 0.61 0.96', 'contours_roman_real_lcdm', 'plot.ipynb cell 1 (load) + cell 2 (printed chi2_bias/'
     'significance)', [f'contours_roman_real_lcdm/data/roman_lcdm_{c}_mcmc' for c in
                      ('baseline', 'limber', 'noRSD', 'hmcode20', 'limber_noRSD_hmcode20')], ('Roman-Real', 'bias')),
    ('584-589, 622, 624, 626, 631', 'Bias significance, Roman-Harmonic', '0.75 0.75 0.56 1.12',
     'contours_roman_fourier_lcdm', 'plot.ipynb cell 1 + cell 2',
     [f'contours_roman_fourier_lcdm/data/roman_lcdm_{c}_mcmc' for c in
      ('baseline', 'limber', 'noRSD', 'hmcode20', 'limber_noRSD_hmcode20')], ('Roman-Harmonic', 'bias')),
    ('584-589, 622, 624, 626, 631', 'Bias significance, Rubin-Real', '1.79 2.05 0.98 2.76',
     'contours_lsst_real_lcdm', 'plot.ipynb cell 1 + cell 2',
     [f'contours_lsst_real_lcdm/data/lsst_lcdm_{c}_mcmc' for c in
      ('baseline', 'limber', 'noRSD', 'hmcode20', 'limber_noRSD_hmcode20')], ('Rubin-Real', 'bias')),
    ('584-589, 622, 624, 626, 631', 'Bias significance, Rubin-Harmonic', '1.97 2.31 1.24 3.12',
     'contours_lsst_fourier_lcdm', 'plot.ipynb cell 1 + cell 2',
     [f'contours_lsst_fourier_lcdm/data/lsst_lcdm_{c}_mcmc' for c in
      ('baseline', 'limber', 'noRSD', 'hmcode20', 'limber_noRSD_hmcode20')], ('Rubin-Harmonic', 'bias')),
    ('620', 'Baseline posterior mean vs fiducial', '0.25 0.18 0.07 0.11',
     'contours_{roman_real,roman_fourier,lsst_real,lsst_fourier}_lcdm',
     'plot.ipynb cell 2, first printed row (dmu = baseline mean - fiducial)',
     [f'contours_{s}_lcdm/data/{p}_lcdm_baseline_mcmc' for s, p in
      (('roman_real', 'roman'), ('roman_fourier', 'roman'), ('lsst_real', 'lsst'), ('lsst_fourier', 'lsst'))], ('all', 'Baseline mean')),
    ('636', 'Baseline FoM (Om,S8)', '2.9e4 3.7e4 9.3e4 1.1e5',
     'contours_roman_real_fourier_lcdm, contours_lsst_real_fourier_lcdm',
     'plot.ipynb cell 3 (printed "Baseline gives FoM", omegam+S8 block)',
     [f'contours_{s}_real_fourier_lcdm/data/{sp}/{s}_lcdm_baseline_mcmc' for s in ('roman', 'lsst')
      for sp in ('real', 'fourier')], ('all', 'Baseline FoM')),
    ('645 (conclusions)', 'Ranges: Limber/noRSD bias "about 1 sigma Roman, 2 sigma Rubin"; HMCode bias '
     '"0.6~0.8 sigma Roman, 0.9~1.3 sigma Rubin"', 'derived from Table II', 'same as Table II', '-', [], ('all', 'bias')),
    ('44 (abstract)', '"biases approaching or exceeding 1 sigma, and exceeding 2 sigma for Rubin in several cases"',
     'qualitative, from Table II', 'same as Table II', '-', [], ('all', 'bias')),
    ('757', 'Appendix C text: "baseline has the least constraining power", "neither ... noticeable inference bias"',
     'qualitative, from Fig. analysis_choice_FoM', 'analysis_choice', 'plot.ipynb cell 2 + cell 4',
     [f'analysis_choice/data/{n}' for n in AC_NAMES], None),
    ('725-744', 'Table IV FoMs (lens samples) and "39% less"', 'Fisher forecasts (paper L740: Fisher analysis)',
     '-', 'not chain-based (Fisher); producing program not audited', [], None),
]


NUM_NOTES = {
    '584-589': 'values are the outdated Mahalanobis r = sqrt(dmu^T C_base^-1 dmu), not the coverage-calibrated n '
               '(see ../bias_coverage_all_lcdm); reproduced 24/24 from the primary chains there',
    '620': 'same metric caveat; dmu = baseline posterior mean - fiducial (Om=0.316, S8 from sigma8=0.81164266)',
    '636': 'FoM = 1/sqrt(det Cov(Om,S8)), ignore_rows 0.2; reproduced from the primary chains in ../bias_coverage_all_lcdm',
    '645': 'Limber/noRSD: Table II gives 0.70-0.75 (Roman) and 1.79-2.31 (Rubin), consistent with "about 1 / 2 sigma". '
           'HMCode: Table II gives 0.61 (Roman-Real) and 0.56 (Roman-Harmonic), 0.98 and 1.24 (Rubin): the Rubin range '
           '0.9~1.3 matches, the Roman range "0.6~0.8" does not (0.56 is below it and no value is near 0.8)',
    '44': 'consistent with Table II (max 1.12 Roman, 2.05-3.12 Rubin for noRSD/Limber+noRSD+HMCode/Limber-harmonic)',
    '757': 'qualitative statements read off the figure; the figure uses pre-final snapshots for 4 of 6 chains',
    '725-744': 'Fisher, not MCMC (L740)',
}


def notebook_outputs(path, pattern):
    nb = json.load(open(path))
    out = []
    for i, c in enumerate(nb['cells']):
        if c['cell_type'] != 'code':
            continue
        for o in c.get('outputs', []):
            txt = ''.join(o.get('text', [])) if 'text' in o else ''.join(o.get('data', {}).get('text/plain', []))
            out += [f'cell {i} (exec {c.get("execution_count")}): {l.strip()}' for l in txt.splitlines()
                    if re.search(pattern, l)]
    return out


def figure_audit(chains):
    tex = open(os.path.join(PAPER, 'main.tex')).read().splitlines()
    inc = [(i + 1, re.search(r'\\includegraphics(\[[^]]*\])?\{([^}]*)\}', l).group(2)) for i, l in enumerate(tex)
           if re.search(r'\\includegraphics', l) and not l.lstrip().startswith('%')]
    fig_val = {'n_includegraphics_uncommented': len(inc), 'n_audited': len(FIGS),
               'includegraphics': [f'L{a}: {b}' for a, b in inc],
               'all_listed': sorted(f'pic/{f[1]}' for f in FIGS) == sorted(b for a, b in inc),
               'lines_match': sorted(f[0] for f in FIGS) == sorted(a for a, b in inc)}
    figs = []
    for line, pic, folder, fn, prog, cdirs, note in FIGS:
        pp = os.path.join(PAPER, 'pic', pic)
        fp = os.path.join(PLOTS, folder, fn)
        rec = {'tex_line': line, 'pic': 'pic/' + pic, 'pic_sha256': sha256(pp), 'folder': folder,
               'folder_file': os.path.relpath(fp, PLOTS), 'folder_file_sha256': sha256(fp) if os.path.exists(fp) else None,
               'program': prog, 'note': note, 'folder_git_status': sh(f'git -C {PLOTS} status --porcelain -- {folder} '
                                                                      f'| head -3') or 'clean',
               'folder_file_mtime': stat(fp)[1] if os.path.exists(fp) else None}
        rec['match'] = ('sha256 identical' if rec['pic_sha256'] == rec['folder_file_sha256'] else
                        'same name, differs (see note)')
        if rec['match'] != 'sha256 identical' and os.path.exists(fp):
            strip = lambda p: re.sub(rb'/CreationDate \(D:[^)]*\)', b'', open(p, 'rb').read())
            if strip(pp) == strip(fp):
                rec['match'] = 'identical except the PDF /CreationDate'
        if cdirs is None:
            rec['chains'] = []
            rec['status'] = 'OK (no chains)' if rec['match'] == 'sha256 identical' else 'OK (no chains; content match)'
        else:
            vs = [copydir_version(d, chains) for d in cdirs]
            rec['chains'] = vs
            if folder == 'chi2_over_cosmology':
                ok = all(v['byte_identical'] for v in vs)
                rec['status'] = 'OK (not MCMC)' if ok else 'CANNOT TRACE'
            else:
                bad = [v for v in vs if v['group'] != 'primary' or not v['byte_identical']]
                if folder == 'analysis_choice':
                    snap = [v for v in vs if 'SNAPSHOT' in v['relation']]
                    rec['status'] = ('WRONG CHAINS (pre-final snapshots)' if snap else
                                     'OK' if all(v['byte_identical'] for v in vs) else 'CANNOT TRACE')
                else:
                    rec['status'] = 'OK' if not bad else 'WRONG CHAINS'
                # copies must predate the figure for the figure to have been made from them
                if os.path.exists(fp):
                    newest = max(mtime_dt(os.path.join(PLOTS, d)) for d in cdirs)
                    rec['copies_newest_dir_mtime'] = iso(newest)
                    rec['figure_after_copies'] = mtime_dt(fp) > newest
        figs.append(rec)
    nums = []
    ps = BCR['paper_sync']
    for lines, q, vals, folder, prog, cdirs, key in NUMS:
        rec = {'tex_lines': lines, 'quantity': q, 'paper_values': vals, 'folder': folder, 'program': prog}
        vs = [copydir_version(d, chains) for d in cdirs]
        rec['chains'] = vs
        if key and cdirs:
            rec['notebook_output'] = []
            for f in folder.replace('{roman_real,roman_fourier,lsst_real,lsst_fourier}', '*').split(', '):
                for nbp in sorted(glob.glob(os.path.join(PLOTS, f, 'plot.ipynb'))):
                    rec['notebook_output'] += [os.path.relpath(nbp, PLOTS) + ': ' + s for s in
                                               notebook_outputs(nbp, r'significance =|Baseline gives FoM')][:12]
        if key:
            items = [p for p in ps if (key[0] == 'all' or p['scenario'] == key[0]) and p['quantity'].startswith(key[1])]
            rec['bias_coverage_paper_sync'] = [f"{p['scenario']} {p['quantity']}: paper {p['paper']} recomputed "
                                               f"{p.get('r_old_2dp') or round(p.get('fom', 0), 1)} "
                                               f"{'MATCH' if p['match'] else 'NO MATCH'}" for p in items]
            rec['paper_sync_all_match'] = all(p['match'] for p in items)
        if not cdirs:
            rec['status'] = ('OK (derived from Table II; see note)' if key else
                             'n/a (not chain-based)' if 'Fisher' in vals else 'see Fig. analysis_choice_FoM')
        elif folder == 'analysis_choice':
            rec['status'] = 'WRONG CHAINS (pre-final snapshots; qualitative statement only)'
        else:
            bad = [v for v in vs if v['group'] != 'primary' or not v['byte_identical']]
            rec['status'] = 'OK' if not bad else 'WRONG CHAINS'
        rec['note'] = NUM_NOTES.get(lines.split(' ')[0].split(',')[0], '')
        if lines.startswith('645'):
            rec['status'] = 'CHAINS OK (via Table II); TEXT RANGE INCONSISTENT'
        nums.append(rec)
    unused = unused_folders(chains)
    return figs, nums, unused, fig_val


UNUSED = [  # folder, what it reads (from the notebooks' loadMCSamples paths)
    ('FoM_all_lcdm', 'FoM_all_lcdm/data/{roman_real,roman_fourier,lsst_real,lsst_fourier}/*_lcdm_*_mcmc'),
    ('contours_all_lcdm', 'contours_all_lcdm/data/*/*_lcdm_baseline_mcmc'),
    ('bias_coverage_all_lcdm', 'reads copies in contours_*_lcdm/data (primary) and legacy copies, by relative path'),
    ('contours_roman_desy6_comparison', 'roman_lcdm_{baseline,limber}_mcmc (primary Roman-Real) + '
                                         'roman_lcdm_desy6_{baseline,limber}_mcmc (DES-Y6 prior, cocoa_approx)'),
    ('contours_roman_xi_2x2pt_lcdm', 'roman_lcdm_2x2pt_mcmc, roman_lcdm_xi_mcmc (real and fourier)'),
    ('projection_effect', 'roman_{lcdm,wcdm}_{2x2pt,xi,xi_gg,xi_ggl,neutrino,tatt,...}_mcmc'),
    ('fisher_vs_mcmc', 'reads cocoa_approx roman_real chains in place: roman_lcdm_baseline_mcmc (primary original), '
                       'roman_wcdm_baseline_mcmc'),
]


def unused_folders(chains):
    out = []
    for folder, what in UNUSED:
        vers = {}
        for c in chains:
            for cp in c.get('copies', []):
                if cp['copy'].startswith(folder + '/'):
                    vers.setdefault(c['group'], 0)
                    vers[c['group']] += 1
        pics = sorted(os.path.basename(p) for p in glob.glob(os.path.join(PLOTS, folder, '**', '*.pdf'),
                                                             recursive=True) if '/data/' not in p)
        out.append({'folder': folder, 'reads': what, 'inventoried_copies_by_version': vers, 'pdfs': pics[:8]})
    return out


def validation(chains, src_bad, figs, fig_val):
    v = {}
    v['sources_rows_size_mtime_unchanged'] = len(src_bad) == 0
    v['sources_changed'] = src_bad[:20]
    prim = [c for c in chains if c['group'] == 'primary']
    v['n_primary'] = len(prim)
    v['ok_primary_20'] = len(prim) == 20
    v['ok_sources_unchanged'] = len(src_bad) == 0
    v['ok_primary_converged'] = all(c['checkpoint'].get('converged') is True for c in prim)
    v['ok_primary_rows_eq_N'] = all(c['rows_eq_progress_N'] is True for c in prim)
    v['ok_figure_list_complete'] = bool(fig_val['all_listed'] and fig_val['lines_match'])
    v['figure_list'] = fig_val
    v['ok_paper_head'] = sh(f'git -C {PAPER} rev-parse HEAD') == PAPER_SHA
    v['data_files_modified_during_run'] = [f"{c['group']} {c['scenario']} {c['setup']}: {d['path']} (mtime {d['mtime']})"
                                           for c in chains for d in c['data_files'] if d.get('modified_during_run')]
    v['ok_all_rows_have_git_evidence'] = all(
        c['git_at_run']['install_repo'].get('evidence') or c['git_at_run']['install_repo'].get('state') for c in chains)
    if not META:
        ac = [c for c in chains if c['group'] == 'analysis_choice']
        v['ok_analysis_choice_traced'] = all(c['original'] for c in ac)
    return v


# ----------------------------------------------------------------------------------------------
# markdown
# ----------------------------------------------------------------------------------------------
def sw_str(c):
    s = (c['config'].get('input.yaml') or {}).get('switches', {})
    if not s:
        return '-'
    if 'adopt_nolimber_gg' in s:   # May-2026 harmonic interface: inverse switch, explicit l_max and bin averaging
        lim = (f"limber_gg={1 - int(s['adopt_nolimber_gg'])} (nolimber_gg={s['adopt_nolimber_gg']}, "
               f"lmax_nolimber={s.get('lmax_nolimber')}, bin_avg={s.get('implement_bin_average')})")
    else:
        lim = f"limber_gg={s.get('adopt_limber_gg')}"
    return f"{lim} RSD_gg/gs={s.get('adopt_RSD_gg')}/{s.get('adopt_RSD_gs')} emul={s.get('non_linear_emul')}"


def rel_str(cp):
    return {True: 'byte-identical', False: 'DIFFERS', None: 'not hashed'}[cp['byte_identical']]


def short(p):
    return p.replace(J + '/', '') if p else '-'


def write_md(res, path):
    L = ['# Paper chain inventory', '',
         f"Generated by `make_inventory.py` ({res['mode']} mode) on {res['generated']}, job {res['job']}; paper "
         f"`main.tex` @ {res['paper_head'][:7]}. Every field below is in `inventory.json`. How each field was "
         'obtained, and what cannot be recovered, is explained in `README.md`.', '',
         'Switch legend: `limber_gg` 1 = Limber for galaxy clustering (0 = non-Limber); `RSD_gg/gs` 1 = linear RSD '
         'on; `emul` = `non_linear_emul` (1 = EuclidEmulator2, 2 = HMCode2020 via CAMB `halofit_version: mead2020`). '
         '"rows = N" compares the chain files with the last `.progress` N.', '']
    groups = [('primary', 'Primary paper chains (Table II, Figs. 7-8, L620, L636)'),
              ('legacy', 'Superseded harmonic-space versions (Feb 2026, renamed `*_legacy`; read only by old plot '
                         'folders)'),
              ('analysis_choice', 'Analysis-choice appendix chains (Fig. analysis_choice_FoM)'),
              ('other', 'Other inputs that are chain-format files')]
    for g, title in groups:
        cs = [c for c in res['chains'] if c['group'] == g]
        L += [f'## {title}', '',
              '| # | chain | scenario / setup | install | run (start .. end) | jobs (f/r) | converged, R-1 | N / rows | files | switches | copies under plots/ |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
        for i, c in enumerate(cs, 1):
            ck, pg, run = c['checkpoint'], c['progress'], c['run']
            jobs = run.get('jobs', [])
            jtxt = (f"{len(jobs)} ({run.get('n_force_restarts', 0)}/{run.get('n_resumes', 0)})" if jobs else
                    'no log' if c['group'] != 'other' else 'evaluate')
            conv = f"{ck.get('converged')}, {ck.get('Rminus1_last', float('nan')):.3f}" if ck else '-'
            nrow = f"{pg.get('last_N', '-')} / {c.get('rows') if c.get('rows') is not None else '-'}"
            if c.get('rows_eq_progress_N') is False:
                nrow += ' MISMATCH'
            cps = '; '.join(f"`{cp['copy']}` ({cp.get('relation') or rel_str(cp)})" for cp in c['copies']) or '-'
            L.append(f"| {i} | `{c['name']}` | {c['scenario']} / {c['setup']} | {c['install']} | "
                     f"{run['start']}{'' if run.get('start_recorded', True) else ' (start not recorded)'} .. "
                     f"{run['end']} | {jtxt} | {conv} | {nrow} | {c['n_chain_files']} | "
                     f"{sw_str(c)} | {cps} |")
        L.append('')
    L += ['## Git state at run time (summary)', '',
          '| chain | install repo HEAD at start | project repo HEAD at start | CosmoLike core | dirty now (install/project) |',
          '|---|---|---|---|---|']
    for c in res['chains']:
        g = c['git_at_run']
        def gs(x):
            if x.get('sha'):
                return f"{x['branch']} @ {x['sha'][:8]} ({x['commit_date'][:10]}; {x['confidence']})"
            return x.get('state', '-')[:120]
        core = g['cosmolike_core']
        L.append(f"| `{c['name']}` ({c['install']}) | {gs(g['install_repo'])} | {gs(g['project_repo'])} | "
                 f"{core['state'][:160]} [{core['confidence'].split(' ')[0]}]"
                 f"{' **core replaced during this run**' if core.get('replaced_during_run') else ''} | "
                 f"{c['dirty_now'].get('install_repo')}/{c['dirty_now'].get('project_repo', '-')} |")
    L += ['', '## Likelihood input files changed after a run started', '',
          'Current sha256 is known; the content at run time is only known when the file is unchanged (mtime before '
          'the run start) or a committed / `*_legacy` copy can be matched (see the per-chain details).', '',
          '| chain | file | mtime now | changed while running? | vs project git HEAD | `*_legacy` sibling |',
          '|---|---|---|---|---|---|']
    for c in res['chains']:
        for d in c['data_files']:
            if d.get('modified_after_run_start'):
                gh = ('-' if 'equals_git_head' not in d else
                      f"{'equal' if d['equals_git_head'] else 'DIFFERS'} (HEAD {d['git_head_date'][:10]})")
                sib = ', '.join(f"{os.path.basename(q['path'])} ({'same as now' if q['sha256'] == d['sha256'] else 'differs from now'}"
                                f"{'; = git HEAD' if q['sha256'] == d.get('git_head_sha256') else ''})"
                                for q in d.get('legacy_siblings', [])) or '-'
                L.append(f"| `{c['name']}` ({c['scenario']}, {c['group']}) | `{short(d['path'])}` | {d['mtime']} | "
                         f"{'**YES** (run ' + c['run']['start'] + ' .. ' + c['run']['end'] + ')' if d.get('modified_during_run') else 'no (after the run)'} | {gh} | {sib} |")
    L += ['', '## Per-chain details', '']
    for c in res['chains']:
        g = c['git_at_run']
        L += [f"### `{c['name']}` - {c['scenario']} / {c['setup']} ({c['role']})", '',
              f"- original: `{c['original']}`"]
        for cp in c['copies']:
            L.append(f"- copy: `plots/{cp['copy']}` - {cp.get('relation') or rel_str(cp)}"
                     f" ({cp['evidence']})")
        if c.get('other_identical_folders'):
            L.append(f"- byte-identical duplicate in the other install: {', '.join('`' + x + '`' for x in c['other_identical_folders'])}")
        if c.get('same_name_folders_elsewhere'):
            L.append(f"- same-name folders elsewhere (not this chain unless listed as identical): "
                     f"{', '.join('`' + short(x) + '`' for x in c['same_name_folders_elsewhere'])}")
        if c.get('copy_checkpoint'):
            L.append(f"- the copy's own `.checkpoint`: converged={c['copy_checkpoint'].get('converged')}, "
                     f"R-1={c['copy_checkpoint'].get('Rminus1_last'):.4f}, last .progress {c['copy_progress'].get('last_time')}"
                     f" N={c['copy_progress'].get('last_N')}, rows={c.get('copy_rows')}")
        run = c['run']
        L.append(f"- run: {run['start']} .. {run['end']} ({run['evidence']})")
        for j in run.get('jobs', []):
            s = j.get('sacct') or {}
            L.append(f"  - job {j.get('jobid')}: {j.get('mode')}; {j.get('job_start')} .. {j.get('job_end')}; "
                     f"{s.get('partition', '?')}/{s.get('account', '?')} {s.get('node', j.get('host'))} "
                     f"[{j.get('node_features') or 'CPU not logged'}] {s.get('state', '')} {s.get('exit', '')}; "
                     f"converged in log: {j.get('converged_in_log')}; `{short(j.get('log'))}`")
        if run.get('note'):
            L.append(f"  - {run['note']}")
        if run.get('progress_note'):
            L.append(f"  - {run['progress_note']}")
        if run.get('other_logs_in_dir'):
            L.append(f"  - other logs in `{short(run.get('sbatch_dir'))}` (other versions): "
                     + '; '.join(run['other_logs_in_dir'][:6]))
        if run.get('cobaya_run_line_now'):
            L.append(f"  - sbatch script now: `{short(run.get('sbatch_script_now'))}`: `{run['cobaya_run_line_now']}`")
        ck, pg = c['checkpoint'], c['progress']
        L.append(f"- convergence: .checkpoint converged={ck.get('converged')}, R-1_last={ck.get('Rminus1_last')}, "
                 f"mpi_size={ck.get('mpi_size')}; .progress: {pg.get('n_checkpoints')} entries, first "
                 f"{pg.get('first_time')} N={pg.get('first_N')}, last {pg.get('last_time')} N={pg.get('last_N')} "
                 f"R-1={pg.get('last_Rminus1')} R-1_cl={pg.get('last_Rminus1_cl')}; chain files {c['n_chain_files']}; "
                 f"rows {c.get('rows')} ({c.get('rows_evidence', '-')}); rows = N: {c.get('rows_eq_progress_N')}")
        ci = c['config'].get('input.yaml') or {}
        L.append(f"- config (input.yaml sha256 {ci.get('sha256', '-')[:12]}): likelihood `{ci.get('likelihood')}`, "
                 f"data_file `{ci.get('data_file')}`, switches {ci.get('switches')}, halofit_version "
                 f"{ci.get('camb_halofit_version')}, Rminus1_stop {ci.get('Rminus1_stop')}, Rminus1_cl_stop "
                 f"{ci.get('Rminus1_cl_stop')}, covmat {ci.get('covmat')}")
        for d in c['data_files']:
            if d['exists']:
                flag = ''
                if d.get('modified_during_run'):
                    flag = ' **MODIFIED WHILE THIS CHAIN WAS RUNNING**'
                elif d['modified_after_run_start']:
                    flag = ' **modified after run start: content at run time not recorded**'
                if d.get('git_head_sha256'):
                    flag += (f"; {'equals' if d['equals_git_head'] else 'DIFFERS FROM'} the project repo HEAD version "
                             f"(committed {d['git_head_date'][:10]}, sha256 {d['git_head_sha256'][:16]})")
                for q in d.get('legacy_siblings', []):
                    flag += f"; sibling `{os.path.basename(q['path'])}` sha256 {q['sha256'][:16]} mtime {q['mtime']}"
                L.append(f"  - {d['key']}: `{short(d['path'])}` sha256 {str(d['sha256'])[:16]} size {d['size']} mtime "
                         f"{d['mtime']}{flag}")
            else:
                L.append(f"  - {d['key']}: `{short(d['path'])}` MISSING")
        for k in ('install_repo', 'project_repo'):
            x = g[k]
            if x.get('sha'):
                L.append(f"- git {k} `{short(x['repo'])}` ({x['origin']}): {x['branch']} @ {x['sha']} "
                         f"(commit {x['commit_date']}); evidence: `{x['evidence']}`; confidence {x['confidence']}"
                         + (f"; HEAD moved during run: {x['moved_during_run']}" if x.get('moved_during_run') else ''))
            else:
                L.append(f"- git {k} `{short(x.get('repo'))}`: {x.get('state')}")
        core = g['cosmolike_core']
        L.append(f"- CosmoLike core: {core['state']} (confidence {core['confidence']}); now: {core['cosmolike_symlink']}"
                 f" (link mtime {core['cosmolike_symlink_mtime']})")
        if core.get('replaced_during_run'):
            L.append(f"  - **{core['replaced_during_run']}**")
        for x in core.get('legacy_dirty_now', [])[:20]:
            L.append(f"  - modified now: {x}")
        for s in c['interface_so_now']:
            L.append(f"- interface library now: `{short(s['so'])}` mtime {s['mtime']}"
                     f"{' (compiled after run start: the binary used by the run is gone)' if s['compiled_after_run_start'] else ''}")
        L.append(f"- uncommitted changes at run time cannot be recovered; tracked files modified now: "
                 f"install {c['dirty_now'].get('install_repo')}, project {c['dirty_now'].get('project_repo', 'n/a')}")
        L.append('')
    open(path, 'w').write('\n'.join(L) + '\n')


def write_audit(res, path):
    L = ['# Paper figure and number audit', '',
         f"Paper `main.tex` @ {res['paper_head'][:7]}; generated by `make_inventory.py` on {res['generated']} "
         f"(job {res['job']}). Status: OK = the program reads the primary chains (byte-identical copies); "
         'WRONG CHAINS = it reads legacy versions or pre-final snapshots; CANNOT TRACE = no program found.', '',
         f"`\\includegraphics` (uncommented) in main.tex: {res['validation']['figure_list']['n_includegraphics_uncommented']}; "
         f"audited: {res['validation']['figure_list']['n_audited']}; list complete: "
         f"{res['validation']['ok_figure_list_complete']}.", '',
         '## Figures', '', '| L | pic | plots folder / file | match | program | chains read | status |',
         '|---|---|---|---|---|---|---|']
    for f in res['figures']:
        ch = 'none'
        if f['chains']:
            groups = {}
            for v in f['chains']:
                groups.setdefault(f"{v['group']} ({v['relation']})", []).append(v['name'])
            ch = '; '.join(f"{len(v)} x {k}" for k, v in groups.items())
        L.append(f"| {f['tex_line']} | `{f['pic']}` | `{f['folder_file']}` | {f['match']} | {f['program']} | {ch} | "
                 f"**{f['status']}** |")
    L += ['', '### Figure notes', '']
    for f in res['figures']:
        bits = []
        if f['note']:
            bits.append(f['note'])
        if 'figure_after_copies' in f:
            bits.append(f"figure file mtime {f['folder_file_mtime']}, newest chain-copy folder {f['copies_newest_dir_mtime']}"
                        f" (figure newer than copies: {f['figure_after_copies']})")
        if f['chains']:
            bits.append('chains: ' + ', '.join(f"`{v['copy']}` -> `{short(v['original'])}` [{v['group']}, {v['relation']}"
                                               f"{', copy converged=' + str(v.get('converged_copy')) if v['group'] == 'analysis_choice' else ''}]"
                                               for v in f['chains']))
        bits.append(f"git status of folder: {f['folder_git_status'].replace(chr(10), '; ')}")
        L.append(f"- L{f['tex_line']} `{f['pic']}`: " + ' | '.join(bits))
    L += ['', '## Chain-based numbers', '', '| L | quantity | paper | folder / program | chains read | status |',
          '|---|---|---|---|---|---|']
    for n in res['numbers']:
        groups = {}
        for v in n['chains']:
            groups.setdefault(f"{v['group']} ({v['relation']})", []).append(v['name'])
        ch = '; '.join(f"{len(v)} x {k}" for k, v in groups.items()) or '-'
        L.append(f"| {n['tex_lines']} | {n['quantity']} | {n['paper_values']} | `{n['folder']}` {n['program']} | {ch} | "
                 f"**{n['status']}** |")
    L += ['', '### Number notes', '']
    seen = set()
    for n in res['numbers']:
        if n.get('note') and n['note'] not in seen:
            seen.add(n['note'])
            L.append(f"- L{n['tex_lines']}: {n['note']}")
    L += ['', '### Number evidence', '']
    for n in res['numbers']:
        if n.get('notebook_output') or n.get('bias_coverage_paper_sync'):
            L.append(f"- L{n['tex_lines']} {n['quantity']}:")
            for s in n.get('notebook_output', []):
                L.append(f"  - notebook output: {s}")
            for s in n.get('bias_coverage_paper_sync', [])[:8]:
                L.append(f"  - independent recomputation (bias_coverage_all_lcdm/results.json paper_sync): {s}")
    L += ['', '## Plot folders that read chains but feed nothing in the paper', '',
          '(`contours_{roman_real,roman_fourier,lsst_real,lsst_fourier}_lcdm` are not listed: their figures are not in '
          'the paper, but their printed numbers are the source of Table II and L620, see above.)', '']
    for u in res['plot_folders_not_used_by_paper']:
        L.append(f"- `{u['folder']}`: {u['reads']}; inventoried copies by version: {u['inventoried_copies_by_version'] or 'none'}")
    open(path, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    sys.exit(main())
