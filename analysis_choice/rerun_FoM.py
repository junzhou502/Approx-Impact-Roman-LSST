#!/usr/bin/env python
"""Rerun cells 0, 1, 2 and 4 of plot.ipynb (the analysis-choice FoM figure, paper main.tex L761) unchanged,
with the notebook's own kernel (plot_dist), and record every number the figure shows.

Task analysis-choice-final-chains-20261216.

  python rerun_FoM.py snapshot  # the same cells on data/_snapshots_20261216/ (the pre-final copies used for the
                                # paper figure until 2026-12-16) + the 2 unchanged chains; the figure goes to
                                # logs/ and is compared with pic/analysis_choice_FoM_snapshot.pdf (reproduction check)
  python rerun_FoM.py final     # the same cells on data/ (final chains); writes pic/analysis_choice_FoM.pdf (by the
                                # notebook's own savefig), pic/analysis_choice_FoM.png, and puts the new outputs
                                # of cells 0, 1, 2, 4 into plot.ipynb (the other cells are left as they are)
  python rerun_FoM.py compare   # old-vs-new table: FoM_snapshot_vs_final.txt / .json

The cell sources are read from plot.ipynb at run time and executed verbatim; the only edits are path
substitutions in snapshot mode (chain folders, output file name). Before the cells, a setup cell sets
getdist.cache_dir inside data/ (the pickle cache then lives with the gitignored copies). After them, a
numbers cell computes, from the same `samples` objects, what cell 4 draws: marginal mean and 68% limits of
Omega_m, sigma_8, S_8, the FoM in (Omega_m, sigma_8) exactly as cell 4 (1/sqrt(det getCov)), its change in %
relative to the baseline (first chain), plus the FoM in (Omega_m, S_8), the per-chain-file FoMs and their
spread (max-min)/combined, and the coverage-calibrated fiducial offset n (posterior-comparison convention).
Needs the ml-3.11 env (nbclient) and the plot_dist Jupyter kernel.
"""
import os, sys, re, json, hashlib, copy, datetime as dt
import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.join(HERE, 'plot.ipynb')
SNAPDIR = './data/_snapshots_20261216/'
SNAP_CHAINS = ['roman_lcdm_baseline_mcmc', 'roman_les_lcdm_baseline_mcmc', 'roman_lcdm_SRDmask_mcmc',
               'roman_les_lcdm_SRDmask_mcmc']
CELLS = [0, 1, 2, 4]
KERNEL = 'plot_dist'   # the notebook's kernelspec (matplotlib 3.10.8, getdist 1.7.5)
JOB = os.environ.get('RERUN_JOB') or os.environ.get('SLURM_JOB_ID', 'nojob')
OUT_JSON = {m: os.path.join(HERE, f'logs/FoM_numbers_{m}_{JOB}.json') for m in ('snapshot', 'final')}

NUMBERS_CELL = r'''
import json, numpy as np
from scipy.special import erfinv
def _wcov(x, w):
    mu = (x * w[:, None]).sum(0) / w.sum(); d = x - mu
    return mu, (d * w[:, None]).T @ d / w.sum()
def _nsig(dmu, C):
    r2 = float(dmu @ np.linalg.solve(C, dmu)); return float(np.sqrt(2) * erfinv(-np.expm1(-r2 / 2))), float(np.sqrt(r2))
_out = []
for _i, _s in enumerate(samples):
    _names = [n.name for n in _s.getParamNames().names]
    _r = dict(index=_i, path=filepaths[_i], label=labels[_i], rows_after_burnin=int(_s.numrows),
              weight_sum=float(np.sum(_s.weights)), marge={})
    for _p in ['omegam', 'sigma8', 'S8']:
        _st = _s.getMargeStats().parWithName(_p)
        _r['marge'][_p] = dict(mean=float(_st.mean), lower68=float(_st.limits[0].lower), upper68=float(_st.limits[0].upper),
                               sd=float(_st.err), fid=float(fiducials[_p]), mean_minus_fid_over_sd=float((_st.mean - fiducials[_p]) / _st.err))
    for _pair in (('omegam', 'sigma8'), ('omegam', 'S8')):
        _a, _b = _names.index(_pair[0]), _names.index(_pair[1])
        _cov = _s.getCov(pars=[_a, _b]); _det = np.linalg.det(_cov)
        _fom = float('nan') if _det <= 0 or not np.isfinite(_det) else float(1.0 / np.sqrt(_det))
        _per = []
        for _c in _s.getSeparateChains():
            _mu, _C = _wcov(_c.samples[:, [_a, _b]], _c.weights)
            _per.append(float(1 / np.sqrt(np.linalg.det(_C))))
        _mean = np.array([_s.mean(_pair[0]), _s.mean(_pair[1])])
        _n, _rr = _nsig(_mean - np.array([fiducials[_pair[0]], fiducials[_pair[1]]]), np.asarray(_cov))
        _key = 'om_' + _pair[1]
        _r['fom_' + _key] = _fom
        _r['per_file_fom_' + _key] = _per
        _r['per_file_rows'] = [int(len(_c.weights)) for _c in _s.getSeparateChains()]
        _r['per_file_spread_' + _key] = float((max(_per) - min(_per)) / _fom)
        _r['fid_n_' + _key] = _n
        _r['fid_r_outdated_' + _key] = _rr
    _out.append(_r)
for _r in _out:
    for _key in ('om_sigma8', 'om_S8'):
        _r['dfom_pct_' + _key] = 100 * (_r['fom_' + _key] - _out[0]['fom_' + _key]) / _out[0]['fom_' + _key]
json.dump(dict(mode=MODE, generated=__import__('datetime').datetime.now().astimezone().isoformat(timespec='seconds'),
               getdist_version=__import__('getdist').__version__, matplotlib_version=__import__('matplotlib').__version__,
               chains=_out), open(OUT_JSON, 'w'), indent=1)
for _r in _out:
    print(f"{_r['label']:24s} rows {_r['rows_after_burnin']:7d}  FoM(Om,s8) {_r['fom_om_sigma8']:10.1f}  dFoM {_r['dfom_pct_om_sigma8']:+7.2f}%  "
          f"FoM(Om,S8) {_r['fom_om_S8']:10.1f}  spread {_r['per_file_spread_om_sigma8']:.3f}  fid n(Om,S8) {_r['fid_n_om_S8']:.3f}")
if PNG:
    fig.savefig(PNG, dpi=300)
print('NUMBERS_CELL_DONE')
'''


def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def run(mode):
    nb = nbformat.read(NB, as_version=4)
    if nb.metadata.get('kernelspec', {}).get('name') != KERNEL:
        sys.exit(f'unexpected kernelspec {nb.metadata.get("kernelspec")}')
    srcs = {i: nb.cells[i].source for i in CELLS}
    for i in CELLS:
        assert nb.cells[i].cell_type == 'code'
        print(f'cell {i}: sha256(source) {sha(srcs[i])[:16]}')
    assert "fig.savefig('pic/analysis_choice_FoM.pdf', dpi=300 )" in srcs[4]
    cache = os.path.join(HERE, 'data', '.getdist_cache', f'getdist-1.7.5_ignore0.2_{mode}')
    if mode == 'snapshot':
        for n in SNAP_CHAINS:
            assert f"'./data/{n}/'" in srcs[2]
            srcs[2] = srcs[2].replace(f"'./data/{n}/'", f"'{SNAPDIR}{n}/'")
        pdf_out = f'logs/analysis_choice_FoM_snapshot_rerun_{JOB}.pdf'
        srcs[4] = srcs[4].replace("'pic/analysis_choice_FoM.pdf'", f"'{pdf_out}'")
        png = f'logs/analysis_choice_FoM_snapshot_rerun_{JOB}.png'
    else:
        png = 'pic/analysis_choice_FoM.png'
    setup = (f"import os, getdist\nos.chdir({HERE!r})\ngetdist.cache_dir = {cache!r}\n"
             f"MODE = {mode!r}; OUT_JSON = {OUT_JSON[mode]!r}; PNG = {png!r}\nprint('cwd', os.getcwd(), 'cache_dir', getdist.cache_dir)")
    tmp = nbformat.v4.new_notebook(metadata=copy.deepcopy(nb.metadata))
    tmp.cells = [nbformat.v4.new_code_cell(setup)] + [nbformat.v4.new_code_cell(srcs[i]) for i in CELLS] + \
                [nbformat.v4.new_code_cell(NUMBERS_CELL)]
    client = NotebookClient(tmp, kernel_name=KERNEL, timeout=5400, resources={'metadata': {'path': HERE}})
    client.execute()
    for c in tmp.cells:
        for o in c.get('outputs', []):
            if o.get('output_type') == 'error':
                sys.exit('cell error: ' + o.get('ename', '') + ' ' + o.get('evalue', ''))
            if o.get('output_type') == 'stream':
                sys.stdout.write(o.get('text', ''))
    if mode == 'final':
        # put the new outputs of cells 0,1,2,4 into plot.ipynb; sources are unchanged (asserted)
        for k, i in enumerate(CELLS):
            t = tmp.cells[k + 1]
            assert t.source == nb.cells[i].source
            nb.cells[i].outputs = t.outputs
            nb.cells[i].execution_count = t.execution_count
        nbformat.write(nb, NB)
        print('updated outputs of cells 0, 1, 2, 4 in plot.ipynb')
    print(f'RERUN_RESULT[{mode}]: OK')


def lab(r):
    return r['label'].replace('$\\times$', 'x')


def pdf_strip(p):
    return re.sub(rb'/CreationDate \(D:[^)]*\)', b'/CreationDate ()', open(p, 'rb').read())


def compare():
    S = json.load(open(OUT_JSON['snapshot']))
    F = json.load(open(OUT_JSON['final']))
    out = dict(task='analysis-choice-final-chains-20261216', job=JOB, snapshot=OUT_JSON['snapshot'], final=OUT_JSON['final'],
               rows=[], checks={})
    L = []
    L.append('# Analysis-choice FoM figure (paper L761): pre-final snapshot chains vs final chains')
    L.append(f'# job {JOB}; cells 0,1,2,4 of plot.ipynb run unchanged (kernel plot_dist, getdist {F["getdist_version"]}, '
             f'matplotlib {F["matplotlib_version"]}); burn-in 0.2 per chain file; 68% limits')
    L.append('# FoM = 1/sqrt(det Cov) as in cell 4 (the figure uses (Omega_m, sigma_8)); dFoM = % vs the baseline LSST x DES-like')
    L.append('')
    hdr = f'{"setup":18s} {"chains":9s} {"rows":>7s} {"Om mean [68%]":>27s} {"s8 mean [68%]":>27s} {"S8 mean [68%]":>27s} ' \
          f'{"FoM(Om,s8)":>10s} {"dFoM%":>7s} {"FoM(Om,S8)":>10s} {"dFoM%":>7s} {"fid n":>6s}'
    L.append(hdr)
    same_unchanged = True
    for s, f in zip(S['chains'], F['chains']):
        assert s['label'] == f['label']
        for tag, r in (('snapshot', s), ('final', f)):
            m = r['marge']
            L.append(f'{lab(r):18s} {tag:9s} {r["rows_after_burnin"]:7d} ' +
                     ' '.join(f'{m[p]["mean"]:.5f} [{m[p]["lower68"]:.5f},{m[p]["upper68"]:.5f}]' for p in ('omegam', 'sigma8', 'S8')) +
                     f' {r["fom_om_sigma8"]:10.1f} {r["dfom_pct_om_sigma8"]:+7.2f} {r["fom_om_S8"]:10.1f} {r["dfom_pct_om_S8"]:+7.2f} {r["fid_n_om_S8"]:6.3f}')
        unchanged = 'tim' in s['path']
        if unchanged:
            # every number of the chain itself must be identical; dFoM is relative to the baseline, which changed
            skip = ('path', 'dfom_pct_om_sigma8', 'dfom_pct_om_S8')
            eq = json.dumps({k: v for k, v in s.items() if k not in skip}, sort_keys=True) == \
                 json.dumps({k: v for k, v in f.items() if k not in skip}, sort_keys=True)
            same_unchanged &= eq
        out['rows'].append(dict(label=s['label'], snapshot_path=s['path'], final_path=f['path'], unchanged_chain=unchanged,
                                snapshot=s, final=f,
                                change_fom_om_sigma8_pct=100 * (f['fom_om_sigma8'] / s['fom_om_sigma8'] - 1),
                                change_dfom_om_sigma8_points=f['dfom_pct_om_sigma8'] - s['dfom_pct_om_sigma8'],
                                shift_in_sd={p: (f['marge'][p]['mean'] - s['marge'][p]['mean']) / f['marge'][p]['sd']
                                             for p in ('omegam', 'sigma8', 'S8')}))
    L.append('')
    L.append('Change snapshot -> final (FoM in %, dFoM in percentage points, mean shifts in units of the final marginal sd):')
    for r in out['rows']:
        L.append(f'  {lab(r):18s} FoM(Om,s8) {r["change_fom_om_sigma8_pct"]:+6.2f}%   dFoM {r["change_dfom_om_sigma8_points"]:+6.2f} pts   '
                 'shift ' + ' '.join(f'{p} {v:+.3f}' for p, v in r['shift_in_sd'].items()) + ('   (unchanged chain)' if r['unchanged_chain'] else ''))
    L.append('')
    L.append('Per-chain-file FoM(Om,s8) of the final chains (burn-in 0.2 per file) and spread = (max-min)/combined:')
    for f in F['chains']:
        L.append(f'  {lab(f):18s} ' + ' '.join(f'{x:9.1f}' for x in f['per_file_fom_om_sigma8']) +
                 f'   spread {f["per_file_spread_om_sigma8"]:.3f}   (Om,S8 spread {f["per_file_spread_om_S8"]:.3f})')
    L.append('Per-chain-file FoM(Om,s8) of the snapshot chains, for reference:')
    for s in S['chains']:
        L.append(f'  {lab(s):18s} ' + ' '.join(f'{x:9.1f}' for x in s['per_file_fom_om_sigma8']) +
                 f'   spread {s["per_file_spread_om_sigma8"]:.3f}')
    # checks
    out['checks']['unchanged_chains_identical'] = same_unchanged
    old_pdf = os.path.join(HERE, 'pic/analysis_choice_FoM_snapshot.pdf')
    rerun_pdf = os.path.join(HERE, f'logs/analysis_choice_FoM_snapshot_rerun_{JOB}.pdf')
    out['checks']['snapshot_rerun_pdf_equals_paper_pdf_except_CreationDate'] = pdf_strip(old_pdf) == pdf_strip(rerun_pdf)
    import math
    out['checks']['finite'] = all(math.isfinite(x) for r in F['chains'] + S['chains']
                                  for x in [r['fom_om_sigma8'], r['fom_om_S8']] + r['per_file_fom_om_sigma8'])
    L.append('')
    for k, v in out['checks'].items():
        L.append(f'check {k}: {v}')
    ok = all(out['checks'].values())
    out['result'] = 'OK' if ok else 'FAILED'
    for p in ('FoM_snapshot_vs_final.txt', 'FoM_snapshot_vs_final.json'):
        if os.path.exists(os.path.join(HERE, p)):
            sys.exit(f'refusing to overwrite {p}')
    open(os.path.join(HERE, 'FoM_snapshot_vs_final.txt'), 'w').write('\n'.join(L) + f'\n\nCOMPARE_RESULT: {out["result"]}\n')
    json.dump(out, open(os.path.join(HERE, 'FoM_snapshot_vs_final.json'), 'w'), indent=1)
    print('\n'.join(L))
    print(f'COMPARE_RESULT: {out["result"]}')


if __name__ == '__main__':
    mode = sys.argv[1]
    compare() if mode == 'compare' else run(mode)
