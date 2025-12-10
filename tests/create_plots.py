import os
import tqdm
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import random

import sys
sys.path.append("../src/")

from utils.classifier_model_helpers import (
    create_efficientnet_v2_with_mask,
    verify_pretrained_weights_classifier,
    print_model_info_classifier,
    freeze_all_except_last_n_blocks,
    print_trainable_blocks,
    create_finetuning_optimizer_classifier,
)
from utils.dataloader_helpers import ISIC2018Dataset
from utils.model_helpers import create_deeplabv3_resnet101

import matplotlib.pyplot as plt
from PIL import Image
import torch
from torchvision import transforms
import torchvision.transforms.functional as TF
import numpy as np

def get_prediction(image_path, segmentation_model_path, ground_truth_path=None, resize_image=False, target_size=(256, 256)):
    """
    Generate segmentation mask and create side-by-side visualization with optional ground truth.
    
    Args:
        image_path: Path to input image
        segmentation_model_path: Path to trained segmentation model checkpoint
        ground_truth_path: Optional path to ground truth mask
        resize_image: Whether to resize the image for display
        target_size: Target size (H, W) if resizing
    
    Returns:
        fig: Matplotlib figure with side-by-side comparison
        mask: Generated segmentation mask as numpy array
        metrics: Dictionary with comparison metrics (if ground truth provided)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg_model = create_deeplabv3_resnet101(num_classes=2, pretrained_backbone=True)
    
    checkpoint = torch.load(segmentation_model_path, map_location=device)
    seg_model.load_state_dict(checkpoint['model_state_dict'])
    seg_model = seg_model.to(device)
    seg_model.eval()
    
    # Load original image
    original_image = Image.open(image_path).convert('RGB')
    original_size = original_image.size  # (W, H) in PIL
    
    # Display image (optionally resized)
    if resize_image:
        display_image = original_image.resize((target_size[1], target_size[0]))  # PIL uses (W, H)
    else:
        display_image = original_image
    
    # Preprocess for model inference (always normalize with ImageNet stats)
    preprocess = transforms.Compose([
        transforms.Resize(target_size),  # Model expects consistent size
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    input_tensor = preprocess(original_image).unsqueeze(0).to(device)
    
    # Generate mask
    with torch.no_grad():
        output = seg_model(input_tensor)
        
        # Handle DeepLabV3 output format
        if isinstance(output, dict):
            output = output['out']
        
        # Get probability map for foreground class
        if output.shape[1] == 2:
            # Binary segmentation: get class 1 (lesion) probabilities
            probs = torch.softmax(output, dim=1)[:, 1]
        else:
            probs = torch.sigmoid(output[:, 0])
        
        # Binarize with threshold
        mask = (probs > 0.5).float()
    
    # Resize mask to match display image size if needed
    if resize_image:
        mask_display = mask.squeeze().cpu()
    else:
        # Resize mask to original image size for visualization
        mask_display = torch.nn.functional.interpolate(
            mask.unsqueeze(1), 
            size=(display_image.size[1], display_image.size[0]),  # (H, W)
            mode='nearest'
        ).squeeze().cpu()
    
    mask_np = mask_display.numpy()
    
    # Load ground truth if provided
    gt_np = None
    metrics = {}
    if ground_truth_path is not None:
        gt_image = Image.open(ground_truth_path).convert('L')
        
        # Resize ground truth to match display size
        if not resize_image:
            gt_image = gt_image.resize((display_image.size[0], display_image.size[1]))
        else:
            gt_image = gt_image.resize((target_size[1], target_size[0]))
        
        gt_np = np.array(gt_image)
        gt_np = (gt_np > 127).astype(np.float32)  # Binarize
        
        # Calculate metrics
        metrics = calculate_metrics(mask_np, gt_np)
    
    # Create visualization
    if ground_truth_path is not None:
        # 5-panel figure with ground truth
        fig, axes = plt.subplots(1, 5, figsize=(25, 5))
        
        # Original image
        axes[0].imshow(display_image)
        axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Ground truth mask
        axes[1].imshow(gt_np, cmap='gray')
        axes[1].set_title('Ground Truth', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        # Predicted mask
        axes[2].imshow(mask_np, cmap='gray')
        axes[2].set_title('Predicted Mask', fontsize=14, fontweight='bold')
        axes[2].axis('off')
        
        # Error map (red = false positive, blue = false negative, white = correct)
        error_map = np.zeros((*mask_np.shape, 3))
        # True positives (white)
        tp = (mask_np == 1) & (gt_np == 1)
        error_map[tp] = [1, 1, 1]
        # False positives (red)
        fp = (mask_np == 1) & (gt_np == 0)
        error_map[fp] = [1, 0, 0]
        # False negatives (blue)
        fn = (mask_np == 0) & (gt_np == 1)
        error_map[fn] = [0, 0, 1]
        # True negatives (black) - already zeros
        
        axes[3].imshow(error_map)
        axes[3].set_title('Error Map\n(Red=FP, Blue=FN, White=TP)', fontsize=12, fontweight='bold')
        axes[3].axis('off')
        
        # Overlay comparison
        axes[4].imshow(display_image)
        axes[4].imshow(gt_np, cmap='Greens', alpha=0.3)  # GT in green
        axes[4].imshow(mask_np, cmap='Reds', alpha=0.3)   # Prediction in red
        axes[4].set_title('Overlay\n(Green=GT, Red=Pred)', fontsize=12, fontweight='bold')
        axes[4].axis('off')
        
        # Add metrics as text
        metrics_text = (
            f"IoU: {metrics['iou']:.4f}\n"
            f"Dice: {metrics['dice']:.4f}\n"
            f"Precision: {metrics['precision']:.4f}\n"
            f"Recall: {metrics['recall']:.4f}\n"
            f"Accuracy: {metrics['accuracy']:.4f}"
        )
        fig.text(0.5, 0.02, metrics_text, ha='center', fontsize=12, 
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
    else:
        # Original 3-panel figure without ground truth
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Original image
        axes[0].imshow(display_image)
        axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Segmentation mask
        axes[1].imshow(mask_np, cmap='gray')
        axes[1].set_title('Segmentation Mask', fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(display_image)
        axes[2].imshow(mask_np, cmap='Reds', alpha=0.5)
        axes[2].set_title('Overlay', fontsize=14, fontweight='bold')
        axes[2].axis('off')
    
    plt.tight_layout()
    if ground_truth_path is not None:
        plt.subplots_adjust(bottom=0.15)  # Make room for metrics text
    
    return fig, mask_np, metrics if ground_truth_path else None


def calculate_metrics(pred, gt):
    """
    Calculate segmentation metrics.
    
    Args:
        pred: Predicted mask (numpy array)
        gt: Ground truth mask (numpy array)
    
    Returns:
        Dictionary with IoU, Dice, Precision, Recall, Accuracy
    """
    pred = pred.flatten().astype(bool)
    gt = gt.flatten().astype(bool)
    
    # True positives, false positives, false negatives, true negatives
    tp = np.sum(pred & gt)
    fp = np.sum(pred & ~gt)
    fn = np.sum(~pred & gt)
    tn = np.sum(~pred & ~gt)
    
    # IoU (Jaccard)
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    
    # Dice coefficient
    dice = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    
    # Precision
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    
    # Recall (Sensitivity)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    # Accuracy
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    # F1 score
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'iou': iou,
        'dice': dice,
        'precision': precision,
        'recall': recall,
        'accuracy': accuracy,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn
    }


def find_matching_groundtruth(image_path, gt_dir):
    """
    Find the corresponding ground truth mask for an image.
    
    Args:
        image_path: Path to the input image
        gt_dir: Directory containing ground truth masks
    
    Returns:
        Path to ground truth mask or None if not found
    """
    # Get image filename without extension
    image_name = Path(image_path).stem  # e.g., "ISIC_0012576"
    
    # Look for matching ground truth file
    gt_path = Path(gt_dir) / f"{image_name}_segmentation.png"
    
    if gt_path.exists():
        return str(gt_path)
    else:
        return None


def generate_stacked_comparison(image_path, gt_path, seg_models, target_size=(256, 256)):
    """
    Generate a stacked comparison showing both models' predictions for the same image.
    
    Args:
        image_path: Path to input image
        gt_path: Path to ground truth mask
        seg_models: Dictionary mapping model names to checkpoint paths
        target_size: Target size (H, W) for inference
    
    Returns:
        fig: Matplotlib figure with stacked comparison
        all_metrics: Dictionary mapping model names to their metrics
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load image and ground truth once
    original_image = Image.open(image_path).convert('RGB')
    gt_image = Image.open(gt_path).convert('L')
    gt_image = gt_image.resize((original_image.size[0], original_image.size[1]))
    gt_np = np.array(gt_image)
    gt_np = (gt_np > 127).astype(np.float32)
    
    # Preprocess for model
    preprocess = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = preprocess(original_image).unsqueeze(0).to(device)
    
    # Generate predictions for all models
    model_predictions = {}
    all_metrics = {}
    
    for model_name, model_path in seg_models.items():
        # Load model
        seg_model = create_deeplabv3_resnet101(num_classes=2, pretrained_backbone=True)
        checkpoint = torch.load(model_path, map_location=device)
        seg_model.load_state_dict(checkpoint['model_state_dict'])
        seg_model = seg_model.to(device)
        seg_model.eval()
        
        # Generate mask
        with torch.no_grad():
            output = seg_model(input_tensor)
            if isinstance(output, dict):
                output = output['out']
            
            if output.shape[1] == 2:
                probs = torch.softmax(output, dim=1)[:, 1]
            else:
                probs = torch.sigmoid(output[:, 0])
            
            mask = (probs > 0.5).float()
        
        # Resize to original size
        mask_display = torch.nn.functional.interpolate(
            mask.unsqueeze(1), 
            size=(original_image.size[1], original_image.size[0]),
            mode='nearest'
        ).squeeze().cpu().numpy()
        
        model_predictions[model_name] = mask_display
        all_metrics[model_name] = calculate_metrics(mask_display, gt_np)
        
        # Clean up
        del seg_model
        torch.cuda.empty_cache()
    
    # Create stacked visualization
    num_models = len(seg_models)
    fig, axes = plt.subplots(num_models, 5, figsize=(25, 5 * num_models))
    
    # Handle single model case (make axes 2D)
    if num_models == 1:
        axes = axes.reshape(1, -1)
    
    for row_idx, (model_name, mask_np) in enumerate(model_predictions.items()):
        metrics = all_metrics[model_name]
        
        # Column 0: Original image
        axes[row_idx, 0].imshow(original_image)
        axes[row_idx, 0].set_title(f'{model_name.upper()}\nOriginal Image', 
                                    fontsize=12, fontweight='bold')
        axes[row_idx, 0].axis('off')
        
        # Column 1: Ground truth
        axes[row_idx, 1].imshow(gt_np, cmap='gray')
        axes[row_idx, 1].set_title('Ground Truth', fontsize=12, fontweight='bold')
        axes[row_idx, 1].axis('off')
        
        # Column 2: Predicted mask
        axes[row_idx, 2].imshow(mask_np, cmap='gray')
        axes[row_idx, 2].set_title('Predicted Mask', fontsize=12, fontweight='bold')
        axes[row_idx, 2].axis('off')
        
        # Column 3: Error map
        error_map = np.zeros((*mask_np.shape, 3))
        tp = (mask_np == 1) & (gt_np == 1)
        error_map[tp] = [1, 1, 1]  # White
        fp = (mask_np == 1) & (gt_np == 0)
        error_map[fp] = [1, 0, 0]  # Red
        fn = (mask_np == 0) & (gt_np == 1)
        error_map[fn] = [0, 0, 1]  # Blue
        
        axes[row_idx, 3].imshow(error_map)
        axes[row_idx, 3].set_title('Error Map\n(Red=FP, Blue=FN, White=TP)', 
                                    fontsize=11, fontweight='bold')
        axes[row_idx, 3].axis('off')
        
        # Column 4: Overlay
        axes[row_idx, 4].imshow(original_image)
        axes[row_idx, 4].imshow(gt_np, cmap='Greens', alpha=0.3)
        axes[row_idx, 4].imshow(mask_np, cmap='Reds', alpha=0.3)
        axes[row_idx, 4].set_title('Overlay\n(Green=GT, Red=Pred)', 
                                    fontsize=11, fontweight='bold')
        axes[row_idx, 4].axis('off')
        
        # Add metrics text below each row
        metrics_text = (
            f"IoU: {metrics['iou']:.4f} | "
            f"Dice: {metrics['dice']:.4f} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"Accuracy: {metrics['accuracy']:.4f}"
        )
        fig.text(0.5, 1 - (row_idx + 0.92) / num_models, metrics_text, 
                ha='center', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.subplots_adjust(hspace=0.3)
    
    return fig, all_metrics


def main():
    # Configuration
    INPUT_DIR = "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data/val/ISIC2018_Task1-2_Validation_Input"
    GT_DIR = "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data/val/ISIC2018_Task1_Validation_GroundTruth"
    OUTPUT_DIR = "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/figs/segmentation_samples"
    
    # Segmentation models
    SEG_MODELS = {
        "star0.0": "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.0/evaluation/best_model.pth",
        "star0.9": "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.4_sizes=0.8_contrast=0.0/evaluation/best_model.pth"
    }
    
    NUM_SAMPLES = 150  # Number of images to visualize
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Find all images in validation directory
    print("=" * 80)
    print("Finding validation images...")
    print("=" * 80)
    
    image_paths = sorted(list(Path(INPUT_DIR).glob("*.jpg")))
    print(f"Found {len(image_paths)} total validation images")
    
    # Randomly sample images
    random.seed(42)  # For reproducibility
    sampled_images = random.sample(image_paths, min(NUM_SAMPLES, len(image_paths)))
    print(f"Selected {len(sampled_images)} images for visualization")
    
    # Create CSV to store metrics
    results = []
    
    print("\n" + "=" * 80)
    print(f"Generating stacked comparison visualizations for {len(sampled_images)} images...")
    print("=" * 80)
    
    for idx, image_path in enumerate(tqdm.tqdm(sampled_images, desc="Processing images")):
        image_name = image_path.stem
        
        # Find ground truth
        gt_path = find_matching_groundtruth(image_path, GT_DIR)
        
        if gt_path is None:
            print(f"\n⚠️  Warning: No ground truth found for {image_name}, skipping...")
            continue
        
        try:
            # Generate stacked comparison for all models
            fig, all_metrics = generate_stacked_comparison(
                image_path=str(image_path),
                gt_path=gt_path,
                seg_models=SEG_MODELS,
                target_size=(256, 256)
            )
            
            # Save single comparison figure
            output_path = os.path.join(OUTPUT_DIR, f"{image_name}_comparison.png")
            plt.savefig(output_path, dpi=600, bbox_inches='tight')
            plt.close()
            
            # Store metrics for all models
            for model_name, metrics in all_metrics.items():
                result_row = {
                    'image_name': image_name,
                    'model': model_name,
                    'iou': metrics['iou'],
                    'dice': metrics['dice'],
                    'precision': metrics['precision'],
                    'recall': metrics['recall'],
                    'accuracy': metrics['accuracy'],
                    'f1': metrics['f1']
                }
                results.append(result_row)
            
        except Exception as e:
            print(f"\n❌ Error processing {image_name}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save metrics to CSV
    if results:
        results_df = pd.DataFrame(results)
        csv_path = os.path.join(OUTPUT_DIR, "segmentation_metrics.csv")
        results_df.to_csv(csv_path, index=False)
        print(f"\n✓ Saved metrics to {csv_path}")
        
        # Print summary statistics
        print("\n" + "=" * 80)
        print("SUMMARY STATISTICS")
        print("=" * 80)
        
        for model_name in SEG_MODELS.keys():
            model_results = results_df[results_df['model'] == model_name]
            print(f"\n{model_name.upper()}:")
            print(f"  Images processed: {len(model_results)}")
            print(f"  Mean IoU:       {model_results['iou'].mean():.4f} ± {model_results['iou'].std():.4f}")
            print(f"  Mean Dice:      {model_results['dice'].mean():.4f} ± {model_results['dice'].std():.4f}")
            print(f"  Mean Precision: {model_results['precision'].mean():.4f} ± {model_results['precision'].std():.4f}")
            print(f"  Mean Recall:    {model_results['recall'].mean():.4f} ± {model_results['recall'].std():.4f}")
            print(f"  Mean Accuracy:  {model_results['accuracy'].mean():.4f} ± {model_results['accuracy'].std():.4f}")
    
    print("\n" + "=" * 80)
    print(f"✓ Complete! Generated {len(sampled_images)} comparison visualizations in {OUTPUT_DIR}")
    print("=" * 80)


if __name__ == "__main__":
    main()