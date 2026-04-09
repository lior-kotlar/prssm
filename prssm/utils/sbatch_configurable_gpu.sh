#!/bin/bash -l
#SBATCH --job-name=gpu_prssm_train
#SBATCH -o logs/%x_%J.out
#SBATCH -e logs/%x_%J.err
#SBATCH --mem=128g
#SBATCH --cpus-per-task=8
#SBATCH --time=32:00:00
#SBATCH --partition=catfish,salmon
#SBATCH --gres=gpu:1
#SBATCH --mail-user=lior.kotlar@mail.huji.ac.il
#SBATCH --mail-type=END,FAIL

# New usage: sbatch -J <JOB_NAME> <THIS_FILE> <PYTHON_SCRIPT> <CONFIG_PATH> [EXTRA_ARGS...]

SCRIPT_PATH=$1
CONFIG_PATH=$2

if [ -z "$SCRIPT_PATH" ]; then
  echo "Error: No python script path provided (Argument 1)."
  exit 1
fi

if [ -z "$CONFIG_PATH" ]; then
  echo "Error: No config file path provided (Argument 2)."
  exit 1
fi

# Shift the first two arguments out so $@ only contains any extra arguments you might add later
shift 2

echo "started"
cd /cs/labs/tsevi/lior.kotlar/prssm

# Force-load the module system
source /etc/profile

# Inject the secret Spack CUDA path
SPACK_CUDA="/usr/local/spack/opt/spack/linux-debian12-x86_64/gcc-12.2.0/cuda-12.3.2-5bv3kyh3bpe5b5pb4acpd4q5gnv23hum"
# Force TensorFlow to look in the lib64 folders inside that directory
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$SPACK_CUDA/lib64:$SPACK_CUDA/extras/CUPTI/lib64
# Tell the XLA JIT Compiler exactly where the CUDA data directory is
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$SPACK_CUDA"

# Activate Python
source .env/bin/activate
echo "Job started on $(hostname)"
echo "Job Name: $SLURM_JOB_NAME"
echo "GPUs allocated: $CUDA_VISIBLE_DEVICES"
echo "Running script: $SCRIPT_PATH"
echo "Using config: $CONFIG_PATH"

# Run your hyper-charged PRSSM training!
# The python script expects: python <script_path> <config_path> <job_id>
python "$SCRIPT_PATH" "$CONFIG_PATH" "$SLURM_JOB_NAME" "$SLURM_JOB_ID" "$@"

echo "finished working"