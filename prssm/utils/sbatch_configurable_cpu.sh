#!/bin/bash -l
#SBATCH --job-name=default_training_job
#SBATCH -o logs/%x_%J.out
#SBATCH -e logs/%x_%J.err
#SBATCH --mem=256g
#SBATCH --cpus-per-task=16
#SBATCH --time=30:00:00
#SBATCH --mail-user=lior.kotlar@mail.huji.ac.il
#SBATCH --mail-type=END,FAIL

# New usage: sbatch -J <JOB_NAME> <THIS_FILE> <PYTHON_SCRIPT> <ARG1> <ARG2> ... <ARGN>
SCRIPT_PATH=$1
shift

echo "started"
cd /cs/labs/tsevi/lior.kotlar/PR-SSM
source .env/bin/activate

echo "Job started on $(hostname)"
echo "CPUs allocated: $SLURM_CPUS_PER_TASK"

# =================================================================
# TENSORFLOW CPU MULTI-THREADING OPTIMIZATION
# These environment variables force TF to use all 16 allocated cores
# =================================================================
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export TF_NUM_INTRAOP_THREADS=$SLURM_CPUS_PER_TASK
export TF_NUM_INTEROP_THREADS=2

# Run your actual code
python "$SCRIPT_PATH" "$@"

echo "finished working"