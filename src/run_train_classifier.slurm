#!/usr/bin/env bash
#SBATCH --job-name=ClassifyISIC    # Job name
#SBATCH --output=/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/classification/logs/%x_%j.out
#SBATCH --error=/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/classification/logs/%x_%j.err
#SBATCH --time=12:00:00            # Time limit (HH:MM:SS)
#SBATCH --nodes=1                  # Number of nodes
#SBATCH --ntasks=1                 # Number of tasks
#SBATCH --cpus-per-task=8          # CPU cores
#SBATCH --mem=64G                  # Memory per node
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1          # 1 A100 GPU

# ============================================================================
# SLURM Job Script for EfficientNetV2 Classification Training
# ============================================================================

# Load CUDA and activate conda environment
module load cuda/12.2
source activate neurips_2025

# Create necessary directories
mkdir -p $eval_dir
mkdir -p /cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/classification/logs

# Capture job information
JOB_ID=${SLURM_JOB_ID}
JOB_NAME=${SLURM_JOB_NAME}
OUTPUT_FILE="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/classification/logs/${JOB_NAME}_${JOB_ID}.out"
ERROR_FILE="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/classification/logs/${JOB_NAME}_${JOB_ID}.err"

# Print job information
echo "========================================================"
echo "SLURM Job Information"
echo "========================================================"
echo "Job ID:        $JOB_ID"
echo "Job Name:      $JOB_NAME"
echo "Node:          $SLURMD_NODENAME"
echo "Start Time:    $(date)"
echo "========================================================"
echo ""

# Print experiment configuration
echo "========================================================"
echo "Experiment Configuration"
echo "========================================================"
echo "Script:          $script"
echo "Data Root:       $data_root"
echo "Seg Model:       $seg_model_path"
echo "Output Dir:      $eval_dir"
echo ""
echo "Model Parameters:"
echo "  Variant:       $variant"
echo "  Freeze Blocks: $freeze_blocks"
echo "  Num Classes:   $num_classes"
echo "  Dropout:       $dropout"
echo ""
echo "Training Parameters:"
echo "  Image Size:    $image_size"
echo "  Batch Size:    $batch_size"
echo "  Num Epochs:    $num_epochs"
echo "  Patience:      $patience"
echo ""
echo "Optimization:"
echo "  Backbone LR:   $backbone_lr"
echo "  Classifier LR: $classifier_lr"
echo "  Weight Decay:  $weight_decay"
echo "  Class Weights: $class_weights_flag"
echo "========================================================"
echo ""

# Run the training script
echo "Starting training..."
echo ""

python $script \
    --data_root $data_root \
    --seg_model_path $seg_model_path \
    --eval_dir $eval_dir \
    --variant $variant \
    --num_classes $num_classes \
    --dropout $dropout \
    --freeze_block $freeze_block \
    --image_size $image_size \
    --batch_size $batch_size \
    --num_epochs $num_epochs \
    --backbone_lr $backbone_lr \
    --classifier_lr $classifier_lr \
    --weight_decay $weight_decay \
    --patience $patience \

# Capture exit code
PYTHON_EXIT_CODE=$?

echo ""
echo "========================================================"
echo "Training completed with exit code: $PYTHON_EXIT_CODE"
echo "End Time: $(date)"
echo "========================================================"

# Copy log files to experiment directory
if [ -d "${eval_dir}" ]; then
    mkdir -p "${eval_dir}/logs"
    
    echo "Copying log files to ${eval_dir}/logs/"
    cp "${OUTPUT_FILE}" "${eval_dir}/logs/job_${JOB_ID}.out" 2>/dev/null || true
    cp "${ERROR_FILE}" "${eval_dir}/logs/job_${JOB_ID}.err" 2>/dev/null || true
    
    # Create a summary file
    cat > "${eval_dir}/logs/job_info.txt" << EOF
Job ID: $JOB_ID
Job Name: $JOB_NAME
Node: $SLURMD_NODENAME
Start Time: $(date)
Exit Code: $PYTHON_EXIT_CODE

Configuration:
  Variant: $variant
  Freeze Blocks: $freeze_blocks
  Backbone LR: $backbone_lr
  Classifier LR: $classifier_lr
  Dropout: $dropout
  Weight Decay: $weight_decay
  Class Weights: $class_weights_flag
EOF
    
    # Delete original log files from logs directory
    rm -f "${OUTPUT_FILE}"
    rm -f "${ERROR_FILE}"
    
    echo "Logs saved to ${eval_dir}/logs/"
fi

# Deactivate conda environment
conda deactivate

# Exit with the Python script's exit code
exit $PYTHON_EXIT_CODE