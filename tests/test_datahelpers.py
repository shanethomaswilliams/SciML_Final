import os
import tqdm
import types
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
    L2SPLoss,
)
from utils.training_helpers import (
    train_one_epoch,
    validate_one_epoch,
)


def main():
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
    IMAGE_SIZE = (256, 256)
    BATCH_SIZE = 16
    NUM_EPOCHS = 20
    BACKBONE_LR = 1e-5    # Lower LR for pretrained backbone (if unfrozen)
    CLASSIFIER_LR = 1e-4  # Higher LR for classifier
    
    # Loss weights
    FOCAL_WEIGHT = 1.0
    GIOU_WEIGHT = 0.5
    L2SP_WEIGHT = 0.01 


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
        num_workers=4,
        augment_train=True,
    )

    test_loader = create_test_dataloader(
        images_dir=TEST_IMAGES_DIR,
        masks_dir=TEST_MASKS_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        num_workers=4,
    )

    # ==========================================================================
    # Create model with pretrained backbone
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Creating DeepLabV3 with pretrained backbone...")
    print("=" * 60)
    
    model = create_deeplabv3_mobilenet(num_classes=2, pretrained_backbone=True)
    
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
    # Create loss: Focal + Generalized IoU + L2-SP
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Creating loss function: Focal + GIoU + L2-SP")
    print("=" * 60)
    
    # Task loss: Focal + GIoU
    task_loss = CombinedLoss()
    task_loss.add_loss(FocalLoss(alpha=0.25, gamma=2.0), weight=FOCAL_WEIGHT, name="focal")
    task_loss.add_loss(GeneralizedIoULoss(), weight=GIOU_WEIGHT, name="giou")
    
    print(f"Task loss:\n{task_loss}")
    
    # Full loss with L2-SP regularization
    criterion = L2SPLoss(
        task_loss=task_loss,
        model=model,
        pretrained_state_dict=pretrained_state,
        alpha=L2SP_WEIGHT,
    )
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

    # ==========================================================================
    # Training loop
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    print(f"\nUsing device: {device}")
    
    best_val_iou = 0.0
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
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
        )
        
        # Validate
        val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=task_loss,  # Use task_loss only for validation (no L2-SP)
            device=device,
            epoch=epoch,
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
        if val_metrics['mean_iou'] > best_val_iou:
            best_val_iou = val_metrics['mean_iou']
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': best_val_iou,
                'val_dice': val_metrics['mean_dice'],
            }, 'best_model.pth')
            print(f"  -> Saved best model (IoU: {best_val_iou:.4f})")

    # ==========================================================================
    # Final evaluation on test set
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Evaluating on test set...")
    print("=" * 60)
    
    # Load best model
    checkpoint = torch.load('best_model.pth')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = validate_one_epoch(
        model=model,
        dataloader=test_loader,
        criterion=task_loss,
        device=device,
        epoch=0,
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
    plt.savefig('training_history.png', dpi=150)
    print("\nSaved training history plot to 'training_history.png'")


if __name__ == "__main__":
    main()