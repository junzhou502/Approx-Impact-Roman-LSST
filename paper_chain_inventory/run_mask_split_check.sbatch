#!/bin/bash
#SBATCH --job-name=mask_split_check
#SBATCH --output=logs/run_mask_split_check_%j.out
#SBATCH --error=logs/run_mask_split_check_%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --partition=kicp
#SBATCH --account=kicp
#SBATCH --qos=kicp
grep -q 'Gold 6248R' /proc/cpuinfo || { echo "RESULT: FAILED wrong CPU type"; exit 3; }
# Task chain-inventory-paper-20261214, audit round 1, caveat 1. Submit from this folder:
#   cd <folder> && sbatch run_mask_split_check.sbatch
# Copied from run_inventory.sbatch (same header, provenance and checks). Pure Python (numpy, pandas,
# scipy, git); reads ~1.7 GB of chain text from the local copies; no CosmoLike .so, no getdist.
set -o pipefail

OUT=$SLURM_SUBMIT_DIR
[ -f $OUT/mask_split_check.py ] && [ -f $OUT/run_mask_split_check.sbatch ] || { echo "RESULT: FAILED submit from the folder containing mask_split_check.py"; exit 1; }
echo "outdir:   $OUT"
LOG=$OUT/logs
J=$SLURM_JOB_ID
JZ=/project/chihway/junzhou
CONDA=$JZ/miniconda3

echo "date:     $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "host:     $(hostname)"
echo "cpu:      $(grep -m1 'model name' /proc/cpuinfo)"
echo "job:      $J"
for r in $JZ/plots $JZ/cocoa_approx $JZ/cocoa_approx/Cocoa/projects/roman_real $JZ/cocoa_approx/Cocoa/projects/roman_fourier \
         $JZ/cocoa_caslake $JZ/cocoa_caslake/Cocoa/projects/roman_real $JZ/cocoa_caslake/Cocoa/projects/lsst_real \
         $JZ/cocoa_caslake/Cocoa/projects/lsst_fourier; do
  echo "repo $r: $(git -C $r rev-parse --abbrev-ref HEAD) $(git -C $r rev-parse HEAD) porcelain=$(git -C $r status --porcelain --untracked-files=no | wc -l) (tracked files only)"
done

for f in mask_split_check.json mask_split_check.txt; do
  [ -e $OUT/$f ] && { echo "RESULT: FAILED $f exists (refusing to overwrite; move it into logs/ first)"; exit 1; }
done

MARK=$LOG/.start_marker_$J
touch $MARK

source $CONDA/etc/profile.d/conda.sh
conda activate cocoa
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo "python:   $(which python) $(python --version 2>&1)"

cd $OUT
python mask_split_check.py > $LOG/mask_split_check_$J.log 2>&1
RC=$?
echo "mask_split_check rc=$RC"
tail -3 $LOG/mask_split_check_$J.log

INPUTS="$JZ/plots/contours_lsst_fourier_lcdm/data $JZ/cocoa_caslake/Cocoa/projects/lsst_fourier/chains \
        $JZ/cocoa_caslake/Cocoa/projects/lsst_fourier/data $JZ/cocoa_caslake/Cocoa/projects/lsst_real/data \
        $JZ/cocoa_approx/Cocoa/projects/roman_real/data $JZ/cocoa_approx/Cocoa/projects/roman_fourier/data \
        $JZ/cocoa_caslake/Cocoa/projects/roman_real/data"
NEWER=$(find $INPUTS -newer $MARK 2>/dev/null | wc -l)
find $INPUTS -newer $MARK 2>/dev/null | head -20 > $LOG/inputs_newer_$J.txt
echo "files in input folders modified during the job: $NEWER (list: logs/inputs_newer_$J.txt)"
rm -f $MARK

ERRS=$(grep -cE 'Traceback|Error|ERROR|LoggedError|Segmentation|Illegal instruction|RuntimeWarning' $LOG/mask_split_check_$J.log)
echo "error lines in mask_split_check log: $ERRS"
grep -q 'MASK_SPLIT_RESULT: OK' $LOG/mask_split_check_$J.log && MS=1 || MS=0
echo "products:"
for f in mask_split_check.json mask_split_check.txt mask_split_check.py run_mask_split_check.sbatch; do
  [ -s $OUT/$f ] && sha256sum $OUT/$f || echo "MISSING $f"
done
if [ $RC -eq 0 ] && [ $MS -eq 1 ] && [ $ERRS -eq 0 ] && [ $NEWER -eq 0 ] && [ -s $OUT/mask_split_check.json ] && [ -s $OUT/mask_split_check.txt ]; then
  echo "RESULT: OK"
else
  echo "RESULT: FAILED rc=$RC mask_split_ok=$MS error_lines=$ERRS inputs_newer=$NEWER"
fi
