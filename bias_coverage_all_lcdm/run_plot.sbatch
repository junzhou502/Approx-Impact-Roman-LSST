#!/bin/bash
#SBATCH --job-name=bias_cov_all
#SBATCH --output=logs/run_plot_%j.out
#SBATCH --error=logs/run_plot_%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=kicp
#SBATCH --account=kicp
#SBATCH --qos=kicp
grep -q 'Gold 6248R' /proc/cpuinfo || { echo "RESULT: FAILED wrong CPU type"; exit 3; }
# Task bias-coverage-all-lcdm-20261212. Submit from this folder:
#   cd <folder> && sbatch run_plot.sbatch   (logs and outputs go to the submit folder)
# Copied from ../contours_roman_desy6_comparison/run_plot.sbatch (same structure: plot.py, then the
# notebook, then compare_runs.py). getdist/numpy only; no CosmoLike .so is loaded, so start_cocoa.sh /
# stop_cocoa.sh are not used. Needs data/SOURCES (run_sources.sbatch) first.
set -o pipefail

OUT=$SLURM_SUBMIT_DIR
[ -f $OUT/plot.py ] && [ -f $OUT/run_plot.sbatch ] || { echo "RESULT: FAILED submit from the folder containing plot.py"; exit 1; }
[ -s $OUT/data/SOURCES ] || { echo "RESULT: FAILED data/SOURCES missing: sbatch run_sources.sbatch first"; exit 1; }
echo "outdir:   $OUT"
LOG=$OUT/logs
J=$SLURM_JOB_ID
JZ=/project/chihway/junzhou
CONDA=$JZ/miniconda3
JUPYTER=$CONDA/envs/ml-3.11/bin/jupyter

echo "date:     $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "host:     $(hostname)"
echo "cpu:      $(grep -m1 'model name' /proc/cpuinfo)"
echo "job:      $J"
for r in $JZ/plots $JZ/paper-accurate-modeling $JZ/cocoa_approx $JZ/cocoa_approx/Cocoa/projects/roman_real \
         $JZ/cocoa_approx/Cocoa/projects/roman_fourier $JZ/cocoa_caslake $JZ/cocoa_caslake/Cocoa/projects/roman_real \
         $JZ/cocoa_caslake/Cocoa/projects/lsst_real $JZ/cocoa_caslake/Cocoa/projects/lsst_fourier; do
  echo "repo $r: $(git -C $r rev-parse --abbrev-ref HEAD) $(git -C $r rev-parse HEAD) porcelain=$(git -C $r status --porcelain --untracked-files=no | wc -l) (tracked files only)"
done

# Never overwrite products that git does not hold: results.json / results.txt / run_info.json may be
# overwritten only if they are committed and unchanged since HEAD (git keeps the old version); an
# existing notebook_run/ (untracked) must be moved away first (e.g. into logs/run<N>_<job>_notebook_run).
# plot.ipynb is regenerated from plot.py by build_notebook.py and is not checked here.
for f in results.json results.txt run_info.json; do
  if [ -e $OUT/$f ]; then
    if ! git -C $OUT ls-files --error-unmatch $f >/dev/null 2>&1 || ! git -C $OUT diff --quiet HEAD -- $f; then
      echo "RESULT: FAILED $f exists and is not committed unchanged (refusing to overwrite)"; exit 1
    fi
  fi
done
[ -e $OUT/notebook_run ] && { echo "RESULT: FAILED notebook_run/ exists (move it into logs/ first)"; exit 1; }
# the previous committed results.json, for a number-by-number comparison with this run
PREV=$(git -C $OUT rev-parse --short HEAD)
if git -C $OUT cat-file -e HEAD:./results.json 2>/dev/null; then
  git -C $OUT show HEAD:./results.json > $LOG/results_prev_${PREV}_$J.json
fi
# the default getdist cache (~/.cache/getdist_cache) must not be touched
GDC=${XDG_CACHE_HOME:-$HOME/.cache}/getdist_cache
ls -la --time-style=full-iso $GDC > $LOG/home_getdist_cache_ls_before_$J.txt 2>&1
stat -c '%y %n' $GDC >> $LOG/home_getdist_cache_ls_before_$J.txt 2>&1

source $CONDA/etc/profile.d/conda.sh
conda activate cocoa
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=$(mktemp -d)
echo "python:   $(which python) $(python --version 2>&1)"

# input folders (the other plots/ folders holding the copies, and the original chain folders) are
# listed before and after; no getdist cache file may appear there
DIRS=$(python - <<EOF
import sys; sys.path.insert(0, '$OUT'); sys.dont_write_bytecode = True
import make_sources as MS, os
rows = [l.split('\t') for l in open('$OUT/data/SOURCES') if not l.startswith('#')][1:]
d = set()
for r in rows:
    if r[0] != '-': d.add(os.path.join(MS.PLOTS, r[0]))
    if r[5] != '-': d.add(os.path.dirname(r[5]))
print(' '.join(sorted(d)))
EOF
)
echo "input folders: $(echo $DIRS | wc -w)"
ls -la --time-style=full-iso $DIRS > $LOG/input_dirs_ls_before_$J.txt
sha256sum $JZ/paper-accurate-modeling/main.tex > $LOG/paper_sha256_before_$J.txt

cd $OUT
echo "=== plot.py (cocoa env) $(date '+%H:%M:%S')"
python $OUT/plot.py 2>&1 | tee $LOG/plot_py_$J.log
rc_py=${PIPESTATUS[0]}
echo "plot.py rc=$rc_py"

echo "=== notebook (kernel cocoa) $(date '+%H:%M:%S')"
$JUPYTER nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=cocoa --ExecutePreprocessor.timeout=-1 $OUT/plot.ipynb \
    2>&1 | tee $LOG/nbconvert_$J.log
rc_nb=${PIPESTATUS[0]}
echo "nbconvert rc=$rc_nb"

echo "=== script vs notebook $(date '+%H:%M:%S')"
python $OUT/compare_runs.py $OUT/results.json $OUT/notebook_run/results.json 2>&1 | tee $LOG/compare_runs_$J.log
rc_cmp=${PIPESTATUS[0]}
if diff $OUT/results.txt $OUT/notebook_run/results.txt > $LOG/diff_results_txt_$J.txt; then
  echo "results.txt identical between script and notebook"; rc_txt=0
else
  echo "results.txt DIFFERS between script and notebook (see $LOG/diff_results_txt_$J.txt)"; rc_txt=1
fi

echo "=== this run vs previous commit $PREV (keys of the previous results.json only) $(date '+%H:%M:%S')"
if [ -s $LOG/results_prev_${PREV}_$J.json ]; then
  python $OUT/compare_runs.py $LOG/results_prev_${PREV}_$J.json $OUT/results.json --subset 2>&1 | tee $LOG/compare_prev_$J.log
  rc_prev=${PIPESTATUS[0]}
else
  echo "no committed results.json at HEAD"; rc_prev=0
fi

echo "=== re-hash every copy and original listed in data/SOURCES $(date '+%H:%M:%S')"
python $OUT/make_sources.py --verify 2>&1 | tee $LOG/verify_sources_$J.log
rc_ver=${PIPESTATUS[0]}

echo "=== error scan"
grep -nE 'ERROR|Error|Traceback|LoggedError|Segmentation|Illegal instruction|not found|\bnan\b|\binf\b' \
    $LOG/plot_py_$J.log $LOG/nbconvert_$J.log $LOG/compare_runs_$J.log $LOG/verify_sources_$J.log \
    $( [ -e $LOG/compare_prev_$J.log ] && echo $LOG/compare_prev_$J.log ) \
    && scan=1 || scan=0
python - <<EOF
import json
nb = json.load(open('$OUT/plot.ipynb'))
bad = [o for c in nb['cells'] if c['cell_type'] == 'code' for o in c.get('outputs', []) if o.get('output_type') == 'error']
print('notebook error outputs:', len(bad))
EOF
nberr=$(python -c "import json; nb=json.load(open('$OUT/plot.ipynb')); print(sum(o.get('output_type')=='error' for c in nb['cells'] if c['cell_type']=='code' for o in c.get('outputs',[])))")

ls -la --time-style=full-iso $DIRS > $LOG/input_dirs_ls_after_$J.txt
sha256sum $JZ/paper-accurate-modeling/main.tex > $LOG/paper_sha256_after_$J.txt
if cmp -s $LOG/input_dirs_ls_before_$J.txt $LOG/input_dirs_ls_after_$J.txt && \
   cmp -s $LOG/paper_sha256_before_$J.txt $LOG/paper_sha256_after_$J.txt; then
  echo "input folders and paper unchanged"; prot=0
else
  echo "INPUT FOLDERS OR PAPER CHANGED"; prot=1
fi
ncache=$(ls -a $DIRS 2>/dev/null | grep -c py_mcsamples)
echo "getdist cache files in input folders: $ncache"
ls -la --time-style=full-iso $GDC > $LOG/home_getdist_cache_ls_after_$J.txt 2>&1
stat -c '%y %n' $GDC >> $LOG/home_getdist_cache_ls_after_$J.txt 2>&1
if cmp -s $LOG/home_getdist_cache_ls_before_$J.txt $LOG/home_getdist_cache_ls_after_$J.txt; then
  echo "default getdist cache $GDC untouched"; homec=0
else
  echo "DEFAULT GETDIST CACHE $GDC CHANGED"; homec=1
fi
echo "getdist cache in this folder:"
find $OUT/data/.getdist_cache -type f -printf '%s %p\n' 2>/dev/null | sort -k2 | tee $LOG/local_getdist_cache_$J.txt
echo "local cache files: $(wc -l < $LOG/local_getdist_cache_$J.txt), total $(du -sh $OUT/data/.getdist_cache 2>/dev/null | cut -f1)"

echo "products:"
sha256sum $OUT/results.txt $OUT/results.json $OUT/run_info.json $OUT/plot.py $OUT/plot.ipynb \
          $OUT/notebook_run/* $OUT/build_notebook.py $OUT/compare_runs.py $OUT/make_sources.py \
          $OUT/run_plot.sbatch $OUT/run_sources.sbatch $OUT/data/SOURCES
date '+%Y-%m-%d %H:%M:%S %Z'
okpy=$(grep -c 'SCRIPT_RESULT: OK' $LOG/plot_py_$J.log)
if [ $rc_py -eq 0 ] && [ $okpy -eq 1 ] && [ $rc_nb -eq 0 ] && [ "$nberr" = "0" ] && [ $rc_cmp -eq 0 ] && [ $rc_prev -eq 0 ] && [ $homec -eq 0 ] && \
   [ $rc_txt -eq 0 ] && [ $rc_ver -eq 0 ] && [ $prot -eq 0 ] && [ $scan -eq 0 ] && [ $ncache -eq 0 ] && \
   [ -s $OUT/results.txt ] && [ -s $OUT/results.json ]; then
  echo "RESULT: OK"
else
  echo "RESULT: FAILED prev=$rc_prev homecache=$homec py=$rc_py script_ok=$okpy nb=$rc_nb nberr=$nberr cmp=$rc_cmp txt=$rc_txt verify=$rc_ver protected=$prot scan=$scan cache=$ncache"
  exit 1
fi
