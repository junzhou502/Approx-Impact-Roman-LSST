#!/bin/bash
#SBATCH --job-name=roman_desy6_cmp
#SBATCH --output=logs/run_plot_%j.out
#SBATCH --error=logs/run_plot_%j.err
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=kicp
#SBATCH --account=kicp
#SBATCH --qos=kicp
grep -q 'Gold 6248R' /proc/cpuinfo || { echo "RESULT: FAILED wrong CPU type"; exit 3; }
# Task roman-desy6-vs-ee2box-contours-20261212 (v2, mean-based bias). Submit from this folder:
#   cd <folder> && sbatch run_plot.sbatch   (logs and outputs go to the submit folder). Copied from
# cocoa_approx/Cocoa/projects/roman_real/plots/om_s8_baseline_vs_desy6_20261106/run_om_s8_fom.sbatch.
# getdist/numpy only; no CosmoLike .so is loaded, so start_cocoa.sh / stop_cocoa.sh are not used.
set -o pipefail

OUT=$SLURM_SUBMIT_DIR
[ -f $OUT/plot.py ] && [ -f $OUT/run_plot.sbatch ] || { echo "RESULT: FAILED submit from the folder containing plot.py"; exit 1; }
echo "outdir:   $OUT"
LOG=$OUT/logs
J=$SLURM_JOB_ID
APX=/project/chihway/junzhou/cocoa_approx/Cocoa/projects/roman_real
CAS=/project/chihway/junzhou/cocoa_caslake/Cocoa/projects/roman_real
A=$APX/chains/roman_lcdm_baseline_mcmc
B=$CAS/chains/roman_lcdm_limber_mcmc
C=$APX/chains/roman_lcdm_desy6_baseline_mcmc
D=$APX/chains/roman_lcdm_desy6_limber_mcmc
OLDNB=/project/chihway/junzhou/plots/contours_roman_real_lcdm
CONDA=/project/chihway/junzhou/miniconda3
JUPYTER=$CONDA/envs/ml-3.11/bin/jupyter
PY_PLOTDIST=$CONDA/envs/plot_dist/bin/python

echo "date:     $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "host:     $(hostname)"
echo "cpu:      $(grep -m1 'model name' /proc/cpuinfo)"
echo "job:      $J"
for r in /project/chihway/junzhou/cocoa_approx $APX /project/chihway/junzhou/cocoa_caslake $CAS; do
  echo "repo $r: $(git -C $r rev-parse --abbrev-ref HEAD) $(git -C $r rev-parse HEAD) porcelain=$(git -C $r status --porcelain | wc -l)"
done

# never overwrite products of an earlier run
for f in $OUT/results.json $OUT/results.txt $OUT/notebook_run/results.json; do
  if [ -e $f ]; then echo "RESULT: FAILED $f exists (refusing to overwrite)"; exit 1; fi
done

source $CONDA/etc/profile.d/conda.sh
conda activate cocoa
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR=$(mktemp -d)
echo "python:   $(which python) $(python --version 2>&1)"

PROT="$A/*.txt $A/.checkpoint $A/.covmat $A/.progress $A/input.yaml $A/updated.yaml
      $B/*.txt $B/.checkpoint $B/.covmat $B/.progress $B/input.yaml $B/updated.yaml
      $C/*.txt $C/.checkpoint $C/.covmat $C/.progress $C/input.yaml $C/updated.yaml
      $D/*.txt $D/.checkpoint $D/.covmat $D/.progress $D/input.yaml $D/updated.yaml
      $APX/chains/roman_baseline_evaluate/1.txt $OLDNB/plot.ipynb"
sha256sum $PROT > $LOG/protected_sha256_before_$J.txt
ls -la $A $B $C $D > $LOG/chain_dirs_ls_before_$J.txt

# A and B are the old notebook's chains: compare with its data/ copies
cmpok=0
for f in 1 2 3 4; do
  cmp $A/$f.txt $OLDNB/data/roman_lcdm_baseline_mcmc/$f.txt || cmpok=1
  cmp $B/$f.txt $OLDNB/data/roman_lcdm_limber_mcmc/$f.txt || cmpok=1
done
echo "cmp A,B vs old-notebook data copies: $([ $cmpok -eq 0 ] && echo IDENTICAL || echo DIFFERENT)"

cd $OUT
echo "=== plot.py (cocoa env) $(date '+%H:%M:%S')"
python $OUT/plot.py 2>&1 | tee $LOG/plot_py_$J.log
rc_py=${PIPESTATUS[0]}
echo "plot.py rc=$rc_py"

echo "=== old-notebook check with getdist of the old notebook's kernel (plot_dist) $(date '+%H:%M:%S')"
$PY_PLOTDIST $OUT/plot.py --old-check-only 2>&1 | tee $LOG/old_check_plot_dist_$J.log
rc_old=${PIPESTATUS[0]}
echo "plot_dist old check rc=$rc_old"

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

echo "=== error scan"
grep -nE 'ERROR|Error|Traceback|LoggedError|Segmentation|Illegal instruction|not found' \
    $LOG/plot_py_$J.log $LOG/old_check_plot_dist_$J.log $LOG/nbconvert_$J.log $LOG/compare_runs_$J.log \
    && scan=1 || scan=0
python - <<EOF
import json
nb = json.load(open('$OUT/plot.ipynb'))
bad = [o for c in nb['cells'] if c['cell_type'] == 'code' for o in c.get('outputs', []) if o.get('output_type') == 'error']
print('notebook error outputs:', len(bad))
EOF

sha256sum $PROT > $LOG/protected_sha256_after_$J.txt
ls -la $A $B $C $D > $LOG/chain_dirs_ls_after_$J.txt
if cmp -s $LOG/protected_sha256_before_$J.txt $LOG/protected_sha256_after_$J.txt && \
   cmp -s $LOG/chain_dirs_ls_before_$J.txt $LOG/chain_dirs_ls_after_$J.txt; then
  echo "protected inputs unchanged"; prot=0
else
  echo "PROTECTED INPUTS CHANGED"; prot=1
fi

FIG=roman_real_lcdm_om_s8_limber_vs_baseline_ee2box_vs_desy6
echo "products:"
sha256sum $OUT/$FIG.pdf $OUT/$FIG.png $OUT/results.txt $OUT/results.json $OUT/plot.py $OUT/plot.ipynb \
          $OUT/notebook_run/* $OUT/build_notebook.py $OUT/compare_runs.py $OUT/run_plot.sbatch
date '+%Y-%m-%d %H:%M:%S %Z'
okpy=$(grep -c 'SCRIPT_RESULT: OK' $LOG/plot_py_$J.log)
if [ $rc_py -eq 0 ] && [ $okpy -eq 1 ] && [ $rc_old -eq 0 ] && [ $rc_nb -eq 0 ] && [ $rc_cmp -eq 0 ] && \
   [ $rc_txt -eq 0 ] && [ $prot -eq 0 ] && [ $cmpok -eq 0 ] && [ $scan -eq 0 ] && \
   [ -s $OUT/$FIG.pdf ] && [ -s $OUT/$FIG.png ] && [ -s $OUT/results.txt ]; then
  echo "RESULT: OK"
else
  echo "RESULT: FAILED py=$rc_py script_ok=$okpy old=$rc_old nb=$rc_nb cmp=$rc_cmp txt=$rc_txt protected=$prot cmpdata=$cmpok scan=$scan"
  exit 1
fi
