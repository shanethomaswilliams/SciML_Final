#!/bin/bash
#
# Comprehensive Hyperparameter Search for EfficientNetV2 Classification
# Usage: bash comprehensive_classification_search.sh ACTION_NAME
#
# This script systematically explores the hyperparameter space to find
# optimal settings for skin lesion classification with mask integration

if [[ -z $1 ]]; then
    ACTION_NAME='list'
else
    ACTION_NAME=$1
fi

#################################################################################################################################
################################################# OUTPUT DIRECTORY IMPORTANT ####################################################
################################################################################################################################# 
export output_dir="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/classification"
################################################################################################################################# 
#################################################################################################################################
#################################################################################################################################

########################### SEARCH CONFIGURATION ################################

## TRAINING PARAMS
export script="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/src/train_classifier.py"

export data_root="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data"

declare -a seg_model_paths=(
    "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.0/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.1/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.3/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.5/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.7/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9/evaluation/best_model.pth"
)

# declare -a seg_model_paths=(
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.0_sizes=0.0_contrast=0.0/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.0_sizes=0.4_contrast=0.0/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.0_sizes=0.4_contrast=0.4/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.0_sizes=0.4_contrast=0.8/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.0_sizes=0.8_contrast=0.0/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.0_sizes=0.8_contrast=0.4/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.0_sizes=0.8_contrast=0.8/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.0_sizes=0.0_contrast=0.4/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.0_sizes=0.0_contrast=0.8/evaluation/best_model.pth"

#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.4_sizes=0.0_contrast=0.0/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.4_sizes=0.4_contrast=0.0/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.4_sizes=0.4_contrast=0.4/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.4_sizes=0.4_contrast=0.8/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.4_sizes=0.8_contrast=0.0/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.4_sizes=0.8_contrast=0.4/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.4_sizes=0.8_contrast=0.8/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.4_sizes=0.0_contrast=0.4/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.4_sizes=0.0_contrast=0.8/evaluation/best_model.pth"

#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.8_sizes=0.0_contrast=0.0/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.8_sizes=0.4_contrast=0.0/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.8_sizes=0.4_contrast=0.4/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.8_sizes=0.4_contrast=0.8/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.8_sizes=0.8_contrast=0.0/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.8_sizes=0.8_contrast=0.4/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.8_sizes=0.8_contrast=0.8/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.8_sizes=0.0_contrast=0.4/evaluation/best_model.pth"
#     "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.8_sizes=0.0_contrast=0.8/evaluation/best_model.pth"
# )

export image_size=256

export batch_size=32

export num_epochs=40

export patience=15

export num_classes=7

########################### HYPERPARAMETER SEARCH SPACE ################################

# MODEL VARIANT: Size/capacity tradeoff
declare -a variants=("l")

# FREEZE STRATEGY: How many blocks to train
# 0 = classifier only, 1 = last block + classifier, 2 = last 2 blocks + classifier
declare -a freeze_blocks=(1)

# LEARNING RATE: Critical for training stability
declare -a backbone_learning_rates=(0.00001)

declare -a classifier_learning_rates=(0.0001)

# DROPOUT: Regularization strength
declare -a dropout_rates=(0.2)

# WEIGHT DECAY: L2 regularization
declare -a weight_decays=(0.001)

# CLASS WEIGHTING: Handle imbalanced dataset
declare -a use_class_weights=("")

########################### EXPERIMENT EXECUTION ################################

# Calculate total number of experiments
total_experiments=0
for variant in "${variants[@]}"; do
    for freeze in "${freeze_blocks[@]}"; do
        for backbone_lr in "${backbone_learning_rates[@]}"; do
            for classifier_lr in "${classifier_learning_rates[@]}"; do
                for dropout in "${dropout_rates[@]}"; do
                    for wd in "${weight_decays[@]}"; do
                        for seg_model_path in "${seg_model_paths[@]}"; do
                            for class_weights in "${use_class_weights[@]}"; do
                                ((total_experiments++))
                            done
                        done
                    done
                done
            done
        done
    done
done

echo "========================================================"
echo "EfficientNetV2 Classification Hyperparameter Search"
echo "========================================================"
echo "Total experiments to run: $total_experiments"
echo "Estimated time with early stopping: $((total_experiments * 20 / 60)) hours"
echo "Output directory: $output_dir"
echo "========================================================"

# Run the comprehensive search
experiment_count=0
for variant in "${variants[@]}"; do
    for freeze in "${freeze_blocks[@]}"; do
        for backbone_lr in "${backbone_learning_rates[@]}"; do
            for classifier_lr in "${classifier_learning_rates[@]}"; do
                for dropout in "${dropout_rates[@]}"; do
                    for wd in "${weight_decays[@]}"; do
                        for class_weights in "${use_class_weights[@]}"; do
                            for seg_model_path in "${seg_model_paths[@]}"; do

                                ((experiment_count++))
                                
                                export seg_model_path=$seg_model_path
                                export variant=$variant
                                export freeze_block=$freeze
                                export backbone_lr=$backbone_lr
                                export classifier_lr=$classifier_lr
                                export dropout=$dropout
                                export weight_decay=$wd
                                export class_weights_flag=$class_weights
                                
                                # Create descriptive experiment name
                                if [[ -z $class_weights_flag ]]; then
                                    class_weights_str="no_weights"
                                else
                                    class_weights_str="class_weights"
                                fi

                                seg_star_weight=$(echo "$seg_model_path" | grep -oP 'star=[0-9.]+' | head -1)
                                seg_edges_weight=$(echo "$seg_model_path" | grep -oP 'edges=[0-9.]+' | head -1)
                                seg_sizes_weight=$(echo "$seg_model_path" | grep -oP 'sizes=[0-9.]+' | head -1)
                                seg_contrast_weight=$(echo "$seg_model_path" | grep -oP 'contrast=[0-9.]+' | head -1)
                                
                                # If extraction failed, set default
                                if [[ -z $seg_star_weight ]]; then
                                    seg_star_weight="star=unknown"
                                fi
                                
                                export train_dir="${output_dir}/seg_${seg_star_weight}_edges=${seg_edges_weight}_sizes=${seg_sizes_weight}_contrast=${seg_contrast_weight}_variant=${variant}_freeze=${freeze}_backbone_lr=${backbone_lr}_classifier_lr=${classifier_lr}_dropout=${dropout}_wd=${weight_decay}_${class_weights_str}"
                                export eval_dir="${train_dir}"
                                mkdir -p $eval_dir
                                
                                echo ""
                                echo "[$experiment_count/$total_experiments] Experiment Configuration:"
                                echo "  Model:         EfficientNetV2-${variant}"
                                echo "  Freeze blocks: ${freeze}"
                                echo "  Backbone LR:   ${backbone_lr}"
                                echo "  Classifier LR: ${classifier_lr}"
                                echo "  Dropout:       ${dropout}"
                                echo "  Weight Decay:  ${weight_decay}"
                                echo "  Class Weights: ${class_weights_str}"
                                echo "  Output:        ${train_dir}"
                                
                                if [[ $ACTION_NAME == 'submit' ]]; then
                                    sbatch < ./run_train_classifier.slurm
                                        
                                elif [[ $ACTION_NAME == 'run_here' ]]; then
                                    bash ./run_train_classifier.slurm
                                
                                elif [[ $ACTION_NAME == 'list' ]]; then
                                    echo "  Status: Listed (dry run)"
                                fi
                            done
                        done
                    done
                done
            done
        done
    done
done

echo ""
echo "========================================================"
echo "Search configuration complete!"
echo "========================================================"
if [[ $ACTION_NAME == 'list' ]]; then
    echo "This was a dry run. To execute:"
    echo "  - Submit to cluster: bash $0 submit"
    echo "  - Run locally:       bash $0 run_here"
fi