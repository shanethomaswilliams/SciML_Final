import os
import tqdm
import types
import random
import argparse
import itertools
import pandas as pd
import matplotlib.pyplot as plt
# PyTorch
import torch

import sys
sys.path.append("../src/")

from utils.dataloader_helpers import (
    create_isic_dataloaders,
    create_test_dataloader,
)
from utils.model_helpers import (
    create_deeplabv3_resnet101,
    create_deeplabv3_mobilenet,
    verify_pretrained_weights,
    print_model_info,
    get_pretrained_state_dict,
    create_finetuning_optimizer,
    print_trainable_status,
    freeze_backbone_train_classifier,
    pretty_print_freeze,
)
from utils.losses import (
    CombinedLoss,
    FocalLoss,
    GeneralizedIoULoss,
    IoULoss,
    L2SPLoss,
    DiceLoss,
    CrossEntropyLoss,
    StarShapeLoss,
    StarShapeLossFast,
    BiophysicalPriorLoss,
    EdgeAwareGradientLoss,
    SizeAspectRatioLoss,
    IntensityContrastLoss,
)
from utils.training_helpers import (
    train_one_epoch,
    validate_one_epoch,
    train_one_epoch_fast
)

def parse_args():
    p = argparse.ArgumentParser()
    ## FIXED PARAMETERS
    p.add_argument("--eval_dir", type=str,
        default="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results",
        help="Evaluation directory you're looking at")
    p.add_argument("--image_size", type=int,
        default=256,
        help="Size of images they are downscaled for training")
    p.add_argument("--batch_size", type=int,
        default=16,
        help="Batch size")
    p.add_argument("--num_epochs", type=int,
        default=20,
        help="Total number of epochs")
    
    ## TRAINING HYPERPARAMS
    p.add_argument("--backbone_lr", type=float,
        default=1e-5,
        help="Learning rate for backbone")
    p.add_argument("--classifier_lr", type=float,
        default=1e-4,
        help="Learning rate for classifier")
    p.add_argument("--patience", type=int,
        default=5,
        help="Patience prior to early stopping"
    )

    ## LOSS HYPERPARAMS
    p.add_argument("--l2sp_weight", type=float,
        default=1e-4,
        help="L2SP Weight")
    p.add_argument("--focal_weight", type=float,
        default=1.0,
        help="Focal Weight")
    p.add_argument("--giou_weight", type=float,
        default=0.01,
        help="GIOU Weight")
    p.add_argument("--ce_weight", type=float,
        default=1.0,
        help="GIOU Weight")
    p.add_argument("--dice_weight", type=float,
        default=1.0,
        help="GIOU Weight")
    p.add_argument("--star_weight", type=float,
        default=0.5,
        help="Star Weight")
    p.add_argument("--edge_aware_weight", type=float,
        default=0.0,
        help="Edge-aware gradient loss weight")
    p.add_argument("--size_aspect_weight", type=float,
        default=0.0,
        help="Size/aspect ratio prior weight")
    p.add_argument("--contrast_weight", type=float,
        default=0.0,
        help="Intensity contrast loss weight")

    # Size/aspect prior params (optional)
    p.add_argument("--size_mean", type=float, default=0.1380,
        help="Expected lesion size as fraction of image")
    p.add_argument("--size_std", type=float, default=0.3125,
        help="Std dev of size prior")
    p.add_argument("--aspect_mean", type=float, default=0.7624,
        help="Expected aspect ratio")
    p.add_argument("--contrast_margin", type=float, default=0.0371,
        help="Minimum contrast margin")

    return p.parse_args()

def main():
    args = parse_args()
    # ==========================================================================
    # Data paths
    # ==========================================================================
    DATA_ROOT = "/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data"

    TRAIN_IMAGES_DIR = os.path.join(DATA_ROOT, "train/ISIC2018_Task1-2_Training_Input")
    TRAIN_MASKS_DIR = os.path.join(DATA_ROOT, "train/ISIC2018_Task1_Training_GroundTruth")

    VAL_IMAGES_DIR = os.path.join(DATA_ROOT, "val/ISIC2018_Task1-2_Validation_Input")
    VAL_MASKS_DIR = os.path.join(DATA_ROOT, "val/ISIC2018_Task1_Validation_GroundTruth")

    TEST_IMAGES_DIR = os.path.join(DATA_ROOT, "test/ISIC2018_Task1-2_Test_Input")
    TEST_MASKS_DIR = os.path.join(DATA_ROOT, "test/ISIC2018_Task1_Test_GroundTruth")

    # ==========================================================================
    # Hyperparameters
    # ==========================================================================
    IMAGE_SIZE = (args.image_size, args.image_size)
    BATCH_SIZE = args.batch_size
    NUM_EPOCHS = args.num_epochs
    BACKBONE_LR = args.backbone_lr   # Lower LR for pretrained backbone (if unfrozen)
    CLASSIFIER_LR = args.classifier_lr  # Higher LR for classifier
    
    # Loss weights
    FOCAL_WEIGHT = args.focal_weight
    GIOU_WEIGHT = args.giou_weight
    DICE_WEIGHT = args.dice_weight
    CE_WEIGHT = args.ce_weight
    L2SP_WEIGHT = args.l2sp_weight
    STAR_WEIGHT = args.star_weight
    EDGE_AWARE_WEIGHT = args.edge_aware_weight
    SIZE_ASPECT_WEIGHT = args.size_aspect_weight
    CONTRAST_WEIGHT = args.contrast_weight

    # ==========================================================================
    # Create dataloaders
    # ==========================================================================
    print("Creating dataloaders...")
    train_loader, val_loader = create_isic_dataloaders(
        train_images_dir=TRAIN_IMAGES_DIR,
        train_masks_dir=TRAIN_MASKS_DIR,
        val_images_dir=VAL_IMAGES_DIR,
        val_masks_dir=VAL_MASKS_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=2,
        augment_train=True,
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
    # Create model with pretrained backbone
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Creating DeepLabV3 with pretrained backbone...")
    print("=" * 60)
    
    model = create_deeplabv3_resnet101(num_classes=2, pretrained_backbone=True)
    
    # Verify pretrained weights loaded correctly
    verify_pretrained_weights(model, verbose=True)

    # ==========================================================================
    # IMPORTANT: Save pretrained state BEFORE freezing layers
    # This is needed for L2-SP regularization
    # ==========================================================================
    print("\nSaving pretrained weights for L2-SP regularization...")
    pretrained_state = get_pretrained_state_dict(model)

    # ==========================================================================
    # Freeze backbone (only train classifier)
    # Options:
    #   - freeze_backbone=True, trainable_backbone_layers=0  -> classifier only
    #   - freeze_backbone=True, trainable_backbone_layers=1  -> classifier + layer4
    #   - freeze_backbone=True, trainable_backbone_layers=2  -> classifier + layer4 + layer3
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Freezing backbone, training classifier only...")
    print("=" * 60)
    freeze_backbone_train_classifier(model, freeze_backbone_bn_stats=True)
    pretty_print_freeze(model)

    # ==========================================================================
    # Setup device
    # ==========================================================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # ==========================================================================
    # Create loss: Focal + Dice + L2-SP
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Creating loss function: Focal + GIoU + L2-SP")
    print("=" * 60)
    
    # Task loss: Focal + GIoU
    task_loss = CombinedLoss()
    if FOCAL_WEIGHT > 0.0:
        task_loss.add_loss(FocalLoss(alpha=0.25, gamma=2.0), weight=FOCAL_WEIGHT, name="focal")
    if GIOU_WEIGHT > 0.0:
        task_loss.add_loss(GeneralizedIoULoss(), weight=GIOU_WEIGHT, name="giou")
    if DICE_WEIGHT > 0.0:
        task_loss.add_loss(DiceLoss(), weight=DICE_WEIGHT, name="dice")
    if CE_WEIGHT > 0.0:
        task_loss.add_loss(CrossEntropyLoss(), weight=CE_WEIGHT, name="cross_entropy")
    if STAR_WEIGHT > 0.0:
        task_loss.add_loss(StarShapeLoss(), weight=STAR_WEIGHT, name="star_shape")

    # Check if any biophysical priors are enabled
    use_biophysical = (EDGE_AWARE_WEIGHT > 0.0 or 
                    SIZE_ASPECT_WEIGHT > 0.0 or 
                    CONTRAST_WEIGHT > 0.0)

    if use_biophysical:
        # Wrap task_loss with biophysical priors
        task_loss = BiophysicalPriorLoss(
            base_loss=task_loss,
            use_edge_aware=(EDGE_AWARE_WEIGHT > 0.0),
            use_size_aspect=(SIZE_ASPECT_WEIGHT > 0.0),
            use_contrast=(CONTRAST_WEIGHT > 0.0),
            lambda_edge=EDGE_AWARE_WEIGHT,
            lambda_size=SIZE_ASPECT_WEIGHT,
            lambda_contrast=CONTRAST_WEIGHT,
            # Prior parameters
            size_mean=args.size_mean,
            size_std=args.size_std,
            aspect_mean=args.aspect_mean,
            contrast_margin=args.contrast_margin,
        )
        print(f"\nBiophysical priors enabled:")
        print(f"  Edge-aware: {EDGE_AWARE_WEIGHT}")
        print(f"  Size/aspect: {SIZE_ASPECT_WEIGHT}")
        print(f"  Contrast: {CONTRAST_WEIGHT}")

    
    
    print(f"Task loss:\n{task_loss}")
    
    # Full loss with L2-SP regularization
    # Conditionally wrap with L2-SP
    if L2SP_WEIGHT > 0.0:
        criterion = L2SPLoss(
            task_loss=task_loss,
            model=model,
            pretrained_state_dict=pretrained_state,
            alpha=L2SP_WEIGHT,
        )
        print(f"\nUsing L2-SP regularization with alpha={L2SP_WEIGHT}")
    else:
        criterion = task_loss
        print("\nNo L2-SP regularization (weight=0.0)")
    criterion = criterion.to(device)
    
    print(f"\nL2-SP alpha: {L2SP_WEIGHT}")

    # ==========================================================================
    # Create optimizer
    # Since backbone is frozen, only classifier params will be optimized
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Creating optimizer...")
    print("=" * 60)
    
    # Option 1: Simple optimizer (only trainable params)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=CLASSIFIER_LR,
        weight_decay=0.01,
    )
    
    # Option 2: Discriminative LRs (if you unfreeze some backbone layers later)
    # optimizer = create_finetuning_optimizer(
    #     model,
    #     backbone_lr=BACKBONE_LR,
    #     classifier_lr=CLASSIFIER_LR,
    # )

    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=NUM_EPOCHS,
        eta_min=1e-6,
    )

    NEEDS_IMAGE = use_biophysical

    # ==========================================================================
    # Training loop
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    print(f"\nUsing device: {device}")
    
    best_val_loss = float('inf')
    patience = args.patience
    history = {
        'train_loss': [], 'val_loss': [],
        'train_iou': [], 'val_iou': [],
        'train_dice': [], 'val_dice': [],
    }

    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{NUM_EPOCHS}")
        print(f"{'='*60}")
        
        # Train one epoch
        # Note: L2SPLoss needs model passed to forward()
        model.train()
        train_metrics = train_one_epoch_fast(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            needs_image=use_biophysical,
        )
        
        # Validate
        model.eval()
        val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=task_loss,  # Use task_loss only for validation (no L2-SP)
            device=device,
            epoch=epoch,
            needs_image=use_biophysical,
        )
        
        # Step scheduler
        scheduler.step()
        
        # Record history
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['train_iou'].append(train_metrics['mean_iou'])
        history['val_iou'].append(val_metrics['mean_iou'])
        history['train_dice'].append(train_metrics['mean_dice'])
        history['val_dice'].append(val_metrics['mean_dice'])
        
        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train Loss: {train_metrics['loss']:.4f} | Val Loss: {val_metrics['loss']:.4f}")
        print(f"  Train IoU:  {train_metrics['mean_iou']:.4f} | Val IoU:  {val_metrics['mean_iou']:.4f}")
        print(f"  Train Dice: {train_metrics['mean_dice']:.4f} | Val Dice: {val_metrics['mean_dice']:.4f}")
        print(f"  LR: {scheduler.get_last_lr()[0]:.2e}")
        
        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            patience_counter = 0

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_val_loss,
                'val_dice': val_metrics['mean_dice'],
            }, f'{args.eval_dir}/best_model.pth')
            print(f"  -> Saved best model (val loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

    # ==========================================================================
    # Final evaluation on test set
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Evaluating on test set...")
    print("=" * 60)
    
    # Load best model
    checkpoint = torch.load(f'{args.eval_dir}/best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = validate_one_epoch(
        model=model,
        dataloader=test_loader,
        criterion=task_loss,
        device=device,
        epoch=0,
        needs_image=use_biophysical,
    )
    
    print(f"\nTest Results:")
    print(f"  Loss: {test_metrics['loss']:.4f}")
    print(f"  IoU:  {test_metrics['mean_iou']:.4f}")
    print(f"  Dice: {test_metrics['mean_dice']:.4f}")
    print(f"  Pixel Acc: {test_metrics['pixel_acc']:.4f}")

    # ==========================================================================
    # Plot training history
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'], label='Val')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss')
    axes[0].legend()
    
    axes[1].plot(history['train_iou'], label='Train')
    axes[1].plot(history['val_iou'], label='Val')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('IoU')
    axes[1].set_title('Mean IoU')
    axes[1].legend()
    
    axes[2].plot(history['train_dice'], label='Train')
    axes[2].plot(history['val_dice'], label='Val')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('Dice')
    axes[2].set_title('Mean Dice')
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig(f'{args.eval_dir}/training_history.png', dpi=150)
    history_df = pd.DataFrame(history)
    history_df['epoch'] = range(1, len(history['train_loss']) + 1)
    history_df = history_df[['epoch', 'train_loss', 'val_loss', 'train_iou', 'val_iou', 'train_dice', 'val_dice']]

    history_path = os.path.join(args.eval_dir, 'training_history.csv')
    history_df.to_csv(history_path, index=False)
    print(f"Saved training history to {history_path}")
    print("\nSaved training history plot to 'training_history.png'")


if __name__ == "__main__":
    main()