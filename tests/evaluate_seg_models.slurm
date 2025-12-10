#!/bin/bash
#SBATCH --job-name=eval_seg_models
#SBATCH --output=/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/figs/seg_eval/eval_%j.out
#SBATCH --error=/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/figs/seg_eval/eval_%j.err
#SBATCH --time=10:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1

# Print job information
echo "Job ID: $SLURM_JOB_ID"
echo "Job name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"
echo ""

# Load modules (adjust based on your cluster setup)
module load cuda/12.2
source activate neurips_2025


# Option 2: Virtual environment
# source /cluster/tufts/hugheslab/swilli26/SCIML_FINAL/venv/bin/activate

# Print environment info
echo "Python: $(which python)"
echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
echo "GPU: $(python -c 'import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")')"
echo ""

# Set environment variables
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

# Run evaluation script
python /cluster/tufts/hugheslab/swilli26/SCIML_FINAL/tests/evaluate_seg_models.py \
    --results_dir /cluster/tufts/hugheslab/swilli26/SCIML_FINAL/figs/seg_eval \
    --image_size 256 \
    --batch_size 16 \
    --output_file model_comparison.csv

echo ""
echo "End time: $(date)"
echo "Job completed!"