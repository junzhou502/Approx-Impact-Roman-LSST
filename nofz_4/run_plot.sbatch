#!/bin/bash
#SBATCH --job-name=nofz_4_plot
#SBATCH --output=logs/run_plot_%j.out
#SBATCH --error=logs/run_plot_%j.err
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=kicp
#SBATCH --account=kicp
#SBATCH --qos=kicp
#SBATCH --no-requeue
# Redraw Figure 8 of the paper (fig:4nofz, pic/4nofz.pdf): executes plot.ipynb in place with its kernel
# (plot_dist) and writes 4nofz.pdf / 4nofz.png in this folder. Submit from this folder:
#   cd <folder> && sbatch run_plot.sbatch
# Structure copied from ../analysis_choice/run_final_chains.sbatch (provenance, refusal, error scan).
set -o pipefail

OUT=$SLURM_SUBMIT_DIR
[ -f $OUT/plot.ipynb ] && [ -d $OUT/data ] || { echo "RESULT: FAILED submit from plots/nofz_4"; exit 1; }
cd $OUT
mkdir -p logs
J=$SLURM_JOB_ID
JZ=/project/chihway/junzhou
CONDA=$JZ/miniconda3
PAPER=$JZ/paper-accurate-modeling
ORIG=$JZ/cocoa_approx/Cocoa/projects/roman_real/data

echo "date:     $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "host:     $(hostname)"
echo "job:      $J"
for r in $JZ/plots $PAPER $JZ/cocoa_approx/Cocoa/projects/roman_real; do
  echo "repo $r: $(git -C $r rev-parse --abbrev-ref HEAD) $(git -C $r rev-parse HEAD) porcelain=$(git -C $r status --porcelain --untracked-files=no | wc -l) (tracked files only)"
done

# inputs: local copies vs the originals in cocoa_approx roman_real/data
for f in fiducial.nz lsst_lens_4cosmolike.nz tim_lens_4cosmolike.nz; do
  a=$(sha256sum data/$f | cut -c1-64); b=$(sha256sum $ORIG/$f 2>/dev/null | cut -c1-64)
  echo "input $f local=$a orig=$b $([ "$a" = "$b" ] && echo same || echo DIFFERENT)"
done
sha256sum $PAPER/main.tex $PAPER/pic/4nofz.pdf > logs/paper_sha_before_$J.txt

source $CONDA/etc/profile.d/conda.sh
conda activate ml-3.11
export OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
$CONDA/envs/ml-3.11/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=plot_dist --ExecutePreprocessor.timeout=600 plot.ipynb > logs/nbconvert_$J.log 2>&1
RC=$?
echo "nbconvert rc=$RC"; tail -5 logs/nbconvert_$J.log
command -v pdftoppm >/dev/null && pdftoppm -png -r 200 -singlefile 4nofz.pdf 4nofz || echo "pdftoppm not available on this node: no PNG written"
sha256sum 4nofz.pdf plot.ipynb

sha256sum $PAPER/main.tex $PAPER/pic/4nofz.pdf > logs/paper_sha_after_$J.txt
cmp -s logs/paper_sha_before_$J.txt logs/paper_sha_after_$J.txt && echo "paper unchanged by the job: 1" || echo "paper unchanged by the job: 0"

ERR=$(grep -ciE 'Traceback|Error' logs/nbconvert_$J.log)
NBERR=$($CONDA/envs/ml-3.11/bin/python -c "import json;nb=json.load(open('plot.ipynb'));print(sum(o.get('output_type')=='error' for c in nb['cells'] for o in c.get('outputs',[])))")
echo "error lines in nbconvert log: $ERR; error outputs in notebook: $NBERR"
if [ $RC -eq 0 ] && [ "$ERR" = "0" ] && [ "$NBERR" = "0" ] && [ -s 4nofz.pdf ] && [ 4nofz.pdf -nt logs/paper_sha_before_$J.txt ]; then
  echo "RESULT: OK"
else
  echo "RESULT: FAILED"
fi
