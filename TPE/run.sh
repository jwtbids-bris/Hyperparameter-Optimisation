#!/bin/bash
#SBATCH --job-name=TPE_digits
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=04:00:00
#SBATCH --mem=16G
#SBATCH --account=chem036964
#SBATCH -o HPC_logs/tpe_%j.out
#SBATCH -e HPC_logs/tpe_%j.err

echo "Job ID: $SLURM_JOB_ID"
echo "Host: $(hostname)"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"

module load languages/python/3.12.3
module load cuda/11.8

source /user/home/sm22599/torch_env/bin/activate
cd "/user/home/sm22599/PML/HPO/TPE"

python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"

python main.py