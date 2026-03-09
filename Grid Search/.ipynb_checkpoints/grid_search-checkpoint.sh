#!/bin/bash
#SBATCH --job-name=CNN_results
#SBATCH --partition=gpu_short
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:12:00
#SBATCH --mem=16G
#SBATCH --account=chem036964
#SBATCH --array=0-863%20
#SBATCH -o HPC_logs/cnn_sweep_%A_%a.out
#SBATCH -e HPC_logs/cnn_sweep_%A_%a.err

echo "Job ID: $SLURM_JOB_ID"
echo "Array task ID: $SLURM_ARRAY_TASK_ID"
echo "Host: $(hostname)"
echo "CUDA visible devices: $CUDA_VISIBLE_DEVICES"

module load languages/python/3.12.3
module load cuda/11.8

source ~/torch_env/bin/activate
cd "/user/home/sm22599/PML/HPO/Grid Search"

python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
python train_model.py