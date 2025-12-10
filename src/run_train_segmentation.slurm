#!/usr/bin/env bash
#SBATCH --job-name=SciML    # Job name
#SBATCH --output=/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/logs/%x_%j.out         # Output file (%j is job ID, %x is job name)
#SBATCH --error=/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/logs/%x_%j.err          # Error file (%j is job ID, %x is job name)
#SBATCH --time=16:00:00            # Time limit (HH:MM:SS)
#SBATCH --nodes=1                  # Number of nodes
#SBATCH --ntasks=1                 # Number of tasks
#SBATCH --cpus-per-task=8         # CPU cores
#SBATCH --mem=32G                 # Memory per node
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100

# Load any necessary modules for your environment
module load cuda/12.2
source activate neurips_2025

mkdir -p $eval_dir

JOB_ID=${SLURM_JOB_ID}
JOB_NAME=${SLURM_JOB_NAME}
OUTPUT_FILE="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/classifier/logs/${JOB_NAME}_${JOB_ID}.out"
ERROR_FILE="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/classifier/logs/${JOB_NAME}_${JOB_ID}.err"

python $script \
    --eval_dir $eval_dir\
    --image_size $image_size\
    --batch_size $batch_size\
    --num_epochs $num_epochs\
    --backbone_lr $backbone_lr\
    --classifier_lr $classifier_lr\
    --patience $patience\
    --eval_dir $eval_dir\
    --l2sp_weight $l2sp_weight\
    --focal_weight $focal_weight\
    --giou_weight $giou_weight\
    --star_weight $star_weight\
    --ce_weight $ce_weight\
    --dice_weight $dice_weight\
    --edge_aware_weight $edge_aware_weight\
    --size_aspect_weight $size_aspect_weight\
    --contrast_weight $contrast_weight\

PYTHON_EXIT_CODE=$?

# Copy log files to output directory
if [ -d "${train_dir}" ]; then
    mkdir -p "${train_dir}/logs"
    cp "${OUTPUT_FILE}" "${train_dir}/logs/logs.out"
    cp "${ERROR_FILE}" "${train_dir}/logs/logs.err"
    
    # Delete original files
    rm -f "${OUTPUT_FILE}"
    rm -f "${ERROR_FILE}"
fi

conda deactivate

    
    