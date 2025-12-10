import os
import torch
import pandas as pd
import argparse
from pathlib import Path

import sys
sys.path.append("../src/")

from utils.dataloader_helpers import (
    create_isic_dataloaders,
    create_test_dataloader,
)
from utils.model_helpers import (
    create_deeplabv3_resnet101,
)
from utils.losses import CrossEntropyLoss
from utils.training_helpers import validate_one_epoch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", type=str,
        default="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/figs/seg_eval",
        help="Root directory containing all model results")
    p.add_argument("--image_size", type=int,
        default=256,
        help="Size of images")
    p.add_argument("--batch_size", type=int,
        default=16,
        help="Batch size for evaluation")
    p.add_argument("--output_file", type=str,
        default="model_comparison.csv",
        help="Output CSV file name")
    return p.parse_args()


def evaluate_model(model, val_loader, test_loader, device):
    """
    Evaluate a model on validation and test sets.
    Returns metrics dict with val and test performance.
    """
    # Use cross-entropy loss for fair comparison
    criterion = CrossEntropyLoss().to(device)
    
    model.eval()
    
    # Validate
    with torch.no_grad():
        val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            epoch=0,
            needs_image=False,
        )
        
        test_metrics = validate_one_epoch(
            model=model,
            dataloader=test_loader,
            criterion=criterion,
            device=device,
            epoch=0,
            needs_image=False,
        )
    
    return {
        'val_dice': val_metrics['mean_dice'],
        'val_iou': val_metrics['mean_iou'],
        'val_ce_loss': val_metrics['loss'],
        'val_pixel_acc': val_metrics['pixel_acc'],
        'test_dice': test_metrics['mean_dice'],
        'test_iou': test_metrics['mean_iou'],
        'test_ce_loss': test_metrics['loss'],
        'test_pixel_acc': test_metrics['pixel_acc'],
    }


def main():
    args = parse_args()
    
    # ==========================================================================
    # DEFINE MODEL PATHS HERE
    # Format: {"model_name": "path/to/best_model.pth"}
    # ==========================================================================
    MODEL_PATHS = {
        "baseline": f"/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.0/evaluation/best_model.pth",
        "star0.1": f"/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.1/evaluation/best_model.pth",
        "star0.3": f"/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.3/evaluation/best_model.pth",
        "star0.5": f"/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.5/evaluation/best_model.pth",
        "star0.7": f"/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.7/evaluation/best_model.pth",
        "star0.9": f"/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9/evaluation/best_model.pth",

        "best_combined": f"/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.00001_l2sp=0.001_focal=0.0_ce=0.0_dice=1.0_star=0.9_edges=0.4_sizes=0.8_contrast=0.0/evaluation/best_model.pth",

    }
    
    # Alternative: Auto-discover all models in results directory
    # MODEL_PATHS = {}
    # for subdir in Path(args.results_dir).iterdir():
    #     if subdir.is_dir():
    #         model_path = subdir / "best_model.pth"
    #         if model_path.exists():
    #             MODEL_PATHS[subdir.name] = str(model_path)
    
    # ==========================================================================
    # Setup
    # ==========================================================================
    DATA_ROOT = "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data"
    
    TRAIN_IMAGES_DIR = os.path.join(DATA_ROOT, "train/ISIC2018_Task1-2_Training_Input")
    TRAIN_MASKS_DIR = os.path.join(DATA_ROOT, "train/ISIC2018_Task1_Training_GroundTruth")
    VAL_IMAGES_DIR = os.path.join(DATA_ROOT, "val/ISIC2018_Task1-2_Validation_Input")
    VAL_MASKS_DIR = os.path.join(DATA_ROOT, "val/ISIC2018_Task1_Validation_GroundTruth")
    TEST_IMAGES_DIR = os.path.join(DATA_ROOT, "test/ISIC2018_Task1-2_Test_Input")
    TEST_MASKS_DIR = os.path.join(DATA_ROOT, "test/ISIC2018_Task1_Test_GroundTruth")
    
    IMAGE_SIZE = (args.image_size, args.image_size)
    BATCH_SIZE = args.batch_size
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # ==========================================================================
    # Create dataloaders (only need to do this once)
    # ==========================================================================
    print("Creating dataloaders...")
    _, val_loader = create_isic_dataloaders(
        train_images_dir=TRAIN_IMAGES_DIR,
        train_masks_dir=TRAIN_MASKS_DIR,
        val_images_dir=VAL_IMAGES_DIR,
        val_masks_dir=VAL_MASKS_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=2,
        augment_train=False,
        extra_val_from_train=400,
    )
    
    test_loader = create_test_dataloader(
        images_dir=TEST_IMAGES_DIR,
        masks_dir=TEST_MASKS_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=2,
    )
    
    # ==========================================================================
    # Evaluate each model
    # ==========================================================================
    results = []
    
    print("\n" + "=" * 80)
    print("EVALUATING MODELS")
    print("=" * 80)
    
    for model_name, model_path in MODEL_PATHS.items():
        print(f"\n{'─' * 80}")
        print(f"Model: {model_name}")
        print(f"Path: {model_path}")
        print(f"{'─' * 80}")
        
        # Check if model exists
        if not os.path.exists(model_path):
            print(f"⚠️  Model not found, skipping...")
            continue
        
        # Create model
        model = create_deeplabv3_resnet101(num_classes=2, pretrained_backbone=False)
        
        # Load checkpoint
        try:
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(device)
            
            # Get training info if available
            train_epoch = checkpoint.get('epoch', 'N/A')
            saved_val_dice = checkpoint.get('val_dice', 'N/A')
            
            print(f"Loaded checkpoint from epoch {train_epoch}")
            print(f"Saved val dice: {saved_val_dice}")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            continue
        
        # Evaluate
        print("\nEvaluating...")
        metrics = evaluate_model(model, val_loader, test_loader, device)
        
        # Add model name to metrics
        metrics['model_name'] = model_name
        metrics['model_path'] = model_path
        results.append(metrics)
        
        # Print results
        print(f"\n📊 Results:")
        print(f"  Validation  - Dice: {metrics['val_dice']:.4f} | IoU: {metrics['val_iou']:.4f} | CE Loss: {metrics['val_ce_loss']:.4f}")
        print(f"  Test        - Dice: {metrics['test_dice']:.4f} | IoU: {metrics['test_iou']:.4f} | CE Loss: {metrics['test_ce_loss']:.4f}")
    
    # ==========================================================================
    # Save results to CSV
    # ==========================================================================
    if results:
        df = pd.DataFrame(results)
        
        # Reorder columns for readability
        column_order = [
            'model_name',
            'val_dice', 'val_iou', 'val_ce_loss', 'val_pixel_acc',
            'test_dice', 'test_iou', 'test_ce_loss', 'test_pixel_acc',
            'model_path'
        ]
        df = df[column_order]
        
        # Sort by test dice (descending)
        df = df.sort_values('test_dice', ascending=False)
        
        # Save to CSV
        output_path = os.path.join(args.results_dir, args.output_file)
        df.to_csv(output_path, index=False)
        
        print("\n" + "=" * 80)
        print("SUMMARY")
        print("=" * 80)
        print(f"\n{df.to_string(index=False)}")
        print(f"\n✅ Results saved to: {output_path}")
        
        # Print best models
        print("\n" + "=" * 80)
        print("TOP PERFORMERS")
        print("=" * 80)
        print(f"\n🥇 Best Val Dice:  {df.iloc[df['val_dice'].argmax()]['model_name']} ({df['val_dice'].max():.4f})")
        print(f"🥇 Best Test Dice: {df.iloc[df['test_dice'].argmax()]['model_name']} ({df['test_dice'].max():.4f})")
        print(f"🥇 Best Val IoU:   {df.iloc[df['val_iou'].argmax()]['model_name']} ({df['val_iou'].max():.4f})")
        print(f"🥇 Best Test IoU:  {df.iloc[df['test_iou'].argmax()]['model_name']} ({df['test_iou'].max():.4f})")
        
    else:
        print("\n⚠️  No models were successfully evaluated!")


if __name__ == "__main__":
    main()