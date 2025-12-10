import os
import tqdm
import argparse
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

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


def parse_args():
    p = argparse.ArgumentParser()
    
    ## DATA PATHS
    p.add_argument("--data_root", type=str,
        default="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/data",
        help="Root directory for data")
    p.add_argument("--seg_model_path", type=str,
        default="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/backbone_lr=0.00001_classifier_lr=0.0001_l2sp=0.001_focal=0.0_ce=1.0_dice=0.0_star=0.1/evaluation/best_model.pth",
        help="Path to trained segmentation model")
    p.add_argument("--eval_dir", type=str,
        default="/cluster/tufts/hugheslab/swilli26/SCIML_FINAL/results/classification",
        help="Evaluation directory for saving results")
    
    ## MODEL PARAMETERS
    p.add_argument("--variant", type=str,
        default="s",
        choices=["s", "m", "l"],
        help="EfficientNetV2 variant (s/m/l)")
    p.add_argument("--num_classes", type=int,
        default=7,
        help="Number of output classes (ISIC has 7)")
    p.add_argument("--dropout", type=float,
        default=0.3,
        help="Dropout rate for classifier")
    p.add_argument("--freeze_block", type=int,
        default=0,
        help="Number of blocks to keep trainable (0=classifier only)")
    
    ## TRAINING HYPERPARAMS
    p.add_argument("--image_size", type=int,
        default=256,
        help="Size of images")
    p.add_argument("--batch_size", type=int,
        default=16,
        help="Batch size")
    p.add_argument("--num_epochs", type=int,
        default=20,
        help="Total number of epochs")
    p.add_argument("--backbone_lr", type=float,
        default=1e-5,
        help="Learning rate for backbone (if unfrozen)")
    p.add_argument("--classifier_lr", type=float,
        default=1e-3,
        help="Learning rate for classifier")
    p.add_argument("--weight_decay", type=float,
        default=0.01,
        help="Weight decay")
    p.add_argument("--patience", type=int,
        default=5,
        help="Patience for early stopping")
    
    ## CLASS WEIGHTING (optional)
    p.add_argument("--use_class_weights", action="store_true",
        help="Use class weights for imbalanced dataset")
    
    return p.parse_args()


def train_one_epoch_classification(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    epoch,
):
    """Train for one epoch on classification task with 4-channel input."""
    model.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Per-class metrics
    num_classes = 7
    per_class_correct = torch.zeros(num_classes)
    per_class_total = torch.zeros(num_classes)
    
    pbar = tqdm.tqdm(dataloader, desc=f"Epoch {epoch} [Train]")
    
    for batch_idx, (images, masks, labels) in enumerate(pbar):
        # images: (B, 3, H, W)
        # masks: (B, H, W) or (B, 1, H, W)
        # labels: (B, num_classes) one-hot encoded
        
        images = images.to(device)
        masks = masks.to(device)
        labels = labels.to(device)
        
        # Convert one-hot labels to class indices
        label_indices = labels.argmax(dim=1)  # (B,)
        
        # Ensure mask has channel dimension
        if masks.dim() == 3:
            masks = masks.unsqueeze(1)  # (B, 1, H, W)
        
        # Concatenate image and mask -> 4 channels
        inputs = torch.cat([images, masks], dim=1)  # (B, 4, H, W)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(inputs)  # (B, num_classes)
        loss = criterion(outputs, label_indices)
        
        # Backward
        loss.backward()
        optimizer.step()
        
        # Metrics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += label_indices.size(0)
        correct += predicted.eq(label_indices).sum().item()
        
        # Per-class accuracy
        for i in range(num_classes):
            mask_i = (label_indices == i)
            per_class_total[i] += mask_i.sum().item()
            per_class_correct[i] += (predicted[mask_i] == i).sum().item()
        
        # Update progress bar
        avg_loss = running_loss / (batch_idx + 1)
        accuracy = 100. * correct / total
        pbar.set_postfix({
            'loss': f'{avg_loss:.4f}',
            'acc': f'{accuracy:.2f}%'
        })
    
    # Calculate per-class accuracy
    per_class_acc = per_class_correct / (per_class_total + 1e-8) * 100
    
    return {
        'loss': running_loss / len(dataloader),
        'accuracy': 100. * correct / total,
        'per_class_acc': per_class_acc.numpy(),
    }


def validate_one_epoch_classification(
    model,
    dataloader,
    criterion,
    device,
    epoch,
):
    """Validate for one epoch on classification task with 4-channel input."""
    model.eval()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Per-class metrics
    num_classes = 7
    per_class_correct = torch.zeros(num_classes)
    per_class_total = torch.zeros(num_classes)
    
    # Confusion matrix
    confusion = torch.zeros(num_classes, num_classes)
    
    pbar = tqdm.tqdm(dataloader, desc=f"Epoch {epoch} [Val]")
    
    with torch.no_grad():
        for batch_idx, (images, masks, labels) in enumerate(pbar):
            images = images.to(device)
            masks = masks.to(device)
            labels = labels.to(device)
            
            label_indices = labels.argmax(dim=1)
            
            # Ensure mask has channel dimension
            if masks.dim() == 3:
                masks = masks.unsqueeze(1)
            
            # Concatenate image and mask -> 4 channels
            inputs = torch.cat([images, masks], dim=1)
            
            outputs = model(inputs)
            loss = criterion(outputs, label_indices)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += label_indices.size(0)
            correct += predicted.eq(label_indices).sum().item()
            
            # Per-class accuracy
            for i in range(num_classes):
                mask_i = (label_indices == i)
                per_class_total[i] += mask_i.sum().item()
                per_class_correct[i] += (predicted[mask_i] == i).sum().item()
            
            # Update confusion matrix
            for t, p in zip(label_indices.cpu(), predicted.cpu()):
                confusion[t.long(), p.long()] += 1
            
            avg_loss = running_loss / (batch_idx + 1)
            accuracy = 100. * correct / total
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}',
                'acc': f'{accuracy:.2f}%'
            })
    
    # Calculate per-class accuracy
    per_class_acc = per_class_correct / (per_class_total + 1e-8) * 100
    
    return {
        'loss': running_loss / len(dataloader),
        'accuracy': 100. * correct / total,
        'per_class_acc': per_class_acc.numpy(),
        'confusion_matrix': confusion.numpy(),
    }


def compute_class_weights(dataset: ISIC2018Dataset) -> torch.Tensor:
    """Compute inverse frequency class weights for imbalanced dataset."""
    distribution = dataset.get_class_distribution()
    class_counts = torch.tensor([distribution[name] for name in dataset.CLASS_NAMES])
    total = class_counts.sum()
    class_weights = total / (len(class_counts) * class_counts)
    return class_weights


def main():
    args = parse_args()
    
    # Create eval directory
    os.makedirs(args.eval_dir, exist_ok=True)
    
    # ==========================================================================
    # Data paths
    # ==========================================================================
    TRAIN_IMAGES_DIR = os.path.join(args.data_root, "train/ISIC2018_Task3_Training_Input")
    TRAIN_CSV = os.path.join(args.data_root, "train/ISIC2018_Task3_Training_GroundTruth/ISIC2018_Task3_Training_GroundTruth.csv")
    
    VAL_IMAGES_DIR = os.path.join(args.data_root, "val/ISIC2018_Task3_Validation_Input")
    VAL_CSV = os.path.join(args.data_root, "val/ISIC2018_Task3_Validation_GroundTruth/ISIC2018_Task3_Validation_GroundTruth.csv")
    
    TEST_IMAGES_DIR = os.path.join(args.data_root, "test/ISIC2018_Task3_Test_Input")
    TEST_CSV = os.path.join(args.data_root, "test/ISIC2018_Task3_Test_GroundTruth/ISIC2018_Task3_Test_GroundTruth.csv")
    
    # ==========================================================================
    # Load segmentation model for mask generation
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Loading segmentation model...")
    print("=" * 60)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seg_model = create_deeplabv3_resnet101(num_classes=2, pretrained_backbone=True)
    
    checkpoint = torch.load(args.seg_model_path, map_location=device)
    seg_model.load_state_dict(checkpoint['model_state_dict'])
    seg_model = seg_model.to(device)
    seg_model.eval()
    
    print(f"Loaded segmentation model from: {args.seg_model_path}")
    
    # ==========================================================================
    # Create datasets
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Creating datasets...")
    print("=" * 60)
    
    target_size = (args.image_size, args.image_size)
    
    train_dataset = ISIC2018Dataset(
        image_dir=TRAIN_IMAGES_DIR,
        csv_path=TRAIN_CSV,
        seg_model=seg_model,
        target_size=target_size,
        device=device,
    )
    
    val_dataset = ISIC2018Dataset(
        image_dir=VAL_IMAGES_DIR,
        csv_path=VAL_CSV,
        seg_model=seg_model,
        target_size=target_size,
        device=device,
    )
    
    test_dataset = ISIC2018Dataset(
        image_dir=TEST_IMAGES_DIR,
        csv_path=TEST_CSV,
        seg_model=seg_model,
        target_size=target_size,
        device=device,
    )
    
    print(f"\nDataset sizes:")
    print(f"  Train: {len(train_dataset)}")
    print(f"  Val:   {len(val_dataset)}")
    print(f"  Test:  {len(test_dataset)}")
    
    print(f"\nTrain class distribution:")
    for class_name, count in train_dataset.get_class_distribution().items():
        print(f"  {class_name}: {count}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    
    # ==========================================================================
    # Create EfficientNetV2 model with 4-channel input
    # ==========================================================================
    print("\n" + "=" * 60)
    print(f"Creating EfficientNetV2-{args.variant.upper()} with 4-channel input...")
    print("=" * 60)
    
    model = create_efficientnet_v2_with_mask(
        variant=args.variant,
        num_classes=args.num_classes,
        pretrained=True,
        dropout=args.dropout,
    )
    
    # Verify pretrained weights (for RGB channels)
    # verify_pretrained_weights_classifier(model, variant=args.variant, verbose=True)
    print_model_info_classifier(model, variant=args.variant)
    
    # ==========================================================================
    # Freeze backbone, train classifier + last n blocks
    # ==========================================================================
    print("\n" + "=" * 60)
    print(f"Freezing backbone (training last {args.freeze_block} blocks + classifier)...")
    print("=" * 60)
    
    freeze_all_except_last_n_blocks(
        model, 
        n=args.freeze_block,
        freeze_bn_stats=True
    )
    print_trainable_blocks(model)
    
    model = model.to(device)
    
    # ==========================================================================
    # Create loss function
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Creating loss function...")
    print("=" * 60)
    
    if args.use_class_weights:
        class_weights = compute_class_weights(train_dataset)
        print(f"Class weights: {class_weights}")
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()
    
    # ==========================================================================
    # Create optimizer
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Creating optimizer...")
    print("=" * 60)
    
    if args.freeze_block > 0:
        # Use discriminative learning rates if backbone is partially unfrozen
        optimizer = create_finetuning_optimizer_classifier(
            model,
            feature_lr=args.backbone_lr,
            classifier_lr=args.classifier_lr,
            weight_decay=args.weight_decay,
        )
    else:
        # Simple optimizer for classifier only
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=args.classifier_lr,
            weight_decay=args.weight_decay,
        )
        print(f"Optimizer: AdamW (lr={args.classifier_lr:.2e})")
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.num_epochs,
        eta_min=1e-6,
    )
    
    # ==========================================================================
    # Training loop
    # ==========================================================================
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Epochs: {args.num_epochs}")
    print(f"Batch size: {args.batch_size}")
    
    best_val_acc = 0.0
    patience_counter = 0
    
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': [],
    }
    
    for epoch in range(1, args.num_epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.num_epochs}")
        print(f"{'='*60}")
        
        # Train
        train_metrics = train_one_epoch_classification(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
        )
        
        # Validate
        val_metrics = validate_one_epoch_classification(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
        )
        
        # Step scheduler
        scheduler.step()
        
        # Record history
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['val_acc'].append(val_metrics['accuracy'])
        
        # Print epoch summary
        print(f"\nEpoch {epoch} Summary:")
        print(f"  Train Loss: {train_metrics['loss']:.4f} | Val Loss: {val_metrics['loss']:.4f}")
        print(f"  Train Acc:  {train_metrics['accuracy']:.2f}% | Val Acc:  {val_metrics['accuracy']:.2f}%")
        print(f"  LR: {scheduler.get_last_lr()[0]:.2e}")
        
        print(f"\n  Per-class Val Accuracy:")
        for i, class_name in enumerate(train_dataset.CLASS_NAMES):
            print(f"    {class_name}: {val_metrics['per_class_acc'][i]:.2f}%")
        
        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            patience_counter = 0
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'val_loss': val_metrics['loss'],
            }, f'{args.eval_dir}/best_model.pth')
            print(f"  -> Saved best model (val acc: {best_val_acc:.2f}%)")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {args.patience} epochs)")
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
    
    test_metrics = validate_one_epoch_classification(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        epoch=0,
    )
    
    print(f"\nTest Results:")
    print(f"  Loss: {test_metrics['loss']:.4f}")
    print(f"  Accuracy: {test_metrics['accuracy']:.2f}%")
    
    print(f"\n  Per-class Test Accuracy:")
    for i, class_name in enumerate(train_dataset.CLASS_NAMES):
        print(f"    {class_name}: {test_metrics['per_class_acc'][i]:.2f}%")
    
    # Save confusion matrix
    confusion_df = pd.DataFrame(
        test_metrics['confusion_matrix'],
        index=train_dataset.CLASS_NAMES,
        columns=train_dataset.CLASS_NAMES,
    )
    confusion_df.to_csv(f'{args.eval_dir}/confusion_matrix.csv')
    print(f"\nSaved confusion matrix to {args.eval_dir}/confusion_matrix.csv")
    
    # ==========================================================================
    # Plot training history
    # ==========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'], label='Val')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(history['train_acc'], label='Train')
    axes[1].plot(history['val_acc'], label='Val')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{args.eval_dir}/training_history.png', dpi=150)
    print(f"\nSaved training history plot to {args.eval_dir}/training_history.png")
    
    # Save history CSV
    history_df = pd.DataFrame(history)
    history_df['epoch'] = range(1, len(history['train_loss']) + 1)
    history_df = history_df[['epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc']]
    history_df.to_csv(f'{args.eval_dir}/training_history.csv', index=False)
    print(f"Saved training history to {args.eval_dir}/training_history.csv")


if __name__ == "__main__":
    main()