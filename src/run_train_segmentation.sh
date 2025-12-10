#!/bin/bash
#
# Comprehensive Evaluations for SAMIL Abstention Model
# Usage: bash evaluate_model.sh
#
# This script systematically explores the hyperparameter space to find
# optimal settings for uncertainty quantification and abstention behavior

if [[ -z $1 ]]; then
    ACTION_NAME='list'
else
    ACTION_NAME=$1
fi
#!/bin/bash
#
# Comprehensive Hyperparameter Search for Abstention Model
# Usage: bash comprehensive_abstention_search.sh ACTION_NAME
#
# This script systematically explores the hyperparameter space to find
# optimal settings for uncertainty quantification and abstention behavior

if [[ -z $1 ]]; then
    ACTION_NAME='list'
else
    ACTION_NAME=$1
fi
#################################################################################################################################
################################################# OUTPUT DIRECTORY IMPORTANT ####################################################
################################################################################################################################# 
export output_dir="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results"
################################################################################################################################# 
#################################################################################################################################
#################################################################################################################################

########################### SEARCH CONFIGURATION ################################

## TRAINING PARAMS (reduced for comprehensive search)
export script="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/src/train_segmentation.py"

export image_size=256

export batch_size=64

export num_epochs=40

export patience=15

########################### HYPERPARAMETER SEARCH SPACE ################################

# LEARNING RATE: Critical for training stability
declare -a backbone_learning_rates=(0.00001)

declare -a classifier_learning_rates=(0.00001)

declare -a l2sp_weights=(0.001)

declare -a focal_weights=(0.0)

declare -a dice_weights=(1.0)

declare -a ce_weights=(0.0)

declare -a star_weights=(0.9)

declare -a giou_weights=(0.0)

declare -a edge_weights=(0.0 0.4 0.8)

declare -a size_weights=(0.0 0.4 0.8)

declare -a contrast_weights=(0.0 0.4 0.8)

########################### EXPERIMENT EXECUTION ################################

# Calculate total number of experiments
total_experiments=0
for backbone_lr in "${backbone_learning_rates[@]}"; do
    for classifier_lr in "${classifier_learning_rates[@]}"; do
        for l2sp in "${l2sp_weights[@]}"; do
            for focal in "${focal_weights[@]}"; do
                for giou in "${giou_weights[@]}"; do
                    for star in "${star_weights[@]}"; do
                        for dice in "${dice_weights[@]}"; do
                            for ce in "${ce_weights[@]}"; do
                                for edge in "${edge_weights[@]}"; do
                                    for size in "${size_weights[@]}"; do
                                        for contrast in "${contrast_weights[@]}"; do
                                            ((total_experiments++))
                                        done
                                    done
                                done
                            done
                        done
                    done
                done
            done
        done
    done
done

echo "Total experiments to run: $total_experiments"
echo "Estimated time with early stopping: $((total_experiments * 15 / 60)) hours"

# Run the comprehensive search
experiment_count=0
for backbone_lr in "${backbone_learning_rates[@]}"; do
    for classifier_lr in "${classifier_learning_rates[@]}"; do
        for l2sp in "${l2sp_weights[@]}"; do
            for focal in "${focal_weights[@]}"; do
                for giou in "${giou_weights[@]}"; do
                    for star in "${star_weights[@]}"; do
                        for dice in "${dice_weights[@]}"; do
                            for ce in "${ce_weights[@]}"; do
                                for edge in "${edge_weights[@]}"; do
                                    for size in "${size_weights[@]}"; do
                                        for contrast in "${contrast_weights[@]}"; do
                                                
                                            ((experiment_count++))
                                            export backbone_lr=$backbone_lr
                                            export classifier_lr=$classifier_lr
                                            export l2sp_weight=$l2sp
                                            export focal_weight=$focal
                                            export giou_weight=$giou
                                            export dice_weight=$dice
                                            export ce_weight=$ce
                                            export star_weight=$star
                                            export edge_aware_weight=$edge
                                            export size_aspect_weight=$size
                                            export contrast_weight=$contrast

                                            export train_dir="${output_dir}/backbone_lr=${backbone_lr}_classifier_lr=${classifier_lr}_l2sp=${l2sp_weight}_focal=${focal_weight}_ce=${ce_weight}_dice=${dice_weight}_star=${star_weight}_edges=${edge_aware_weight}_sizes=${size_aspect_weight}_contrast=${contrast_weight}"
                                            export eval_dir="${train_dir}/evaluation"
                                            mkdir -p $eval_dir
                                            
                                            echo "[$experiment_count/$total_experiments] Running: backbone_lr=${backbone_lr}, classifier_lr=${classifier_lr}, l2sp=${l2sp_weight}, focal=${focal_weight}, cross entropy=${ce_weight}, dice=${dice_weight}, star=${star_weight}, edges=${edge_aware_weight}, sizes=${size_aspect_weight}, contrast=${contrast_weight}]"
                                            
                                            if [[ $ACTION_NAME == 'submit' ]]; then
                                                sbatch < ./run_train_segmentation.slurm
                                                
                                            elif [[ $ACTION_NAME == 'run_here' ]]; then
                                                bash ./run_train_segmentation.slurm
                                            
                                            elif [[ $ACTION_NAME == 'list' ]]; then
                                                echo "Would run: $train_dir"
                                            fi
                                        done
                                    done
                                done
                            done
                        done
                    done
                done
            done
        done
    done
done
