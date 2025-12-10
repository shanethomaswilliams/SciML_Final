"""
Training Utilities for Semantic Segmentation.

Provides modular training and validation functions for DeepLabV3+ models.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from typing import Optional, Dict, Any, Callable, Union
from tqdm import tqdm
import time


# =============================================================================
# Metrics
# =============================================================================

def compute_iou(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = 2,
    ignore_index: int = -100,
) -> Dict[str, float]:
    """
    Compute IoU (Intersection over Union) metrics.
    
    Args:
        pred: (B, C, H, W) logits or (B, H, W) predictions
        target: (B, H, W) ground truth
        num_classes: Number of classes
        ignore_index: Index to ignore
    
    Returns:
        Dictionary with per-class IoU and mean IoU
    """
    if pred.dim() == 4:
        pred = pred.argmax(dim=1)
    
    ious = {}
    valid_classes = 0
    total_iou = 0.0
    
    for cls in range(num_classes):
        pred_mask = (pred == cls)
        target_mask = (target == cls) & (target != ignore_index)
        
        intersection = (pred_mask & target_mask).sum().float()
        union = (pred_mask | target_mask).sum().float()
        
        if union > 0:
            iou = (intersection / union).item()
            ious[f"iou_class_{cls}"] = iou
            total_iou += iou
            valid_classes += 1
        else:
            ious[f"iou_class_{cls}"] = float('nan')
    
    ious["mean_iou"] = total_iou / valid_classes if valid_classes > 0 else 0.0
    
    return ious


def compute_dice(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = 2,
    smooth: float = 1e-6,
) -> Dict[str, float]:
    """
    Compute Dice coefficient metrics.
    
    Args:
        pred: (B, C, H, W) logits or (B, H, W) predictions
        target: (B, H, W) ground truth
        num_classes: Number of classes
        smooth: Smoothing factor
    
    Returns:
        Dictionary with per-class Dice and mean Dice
    """
    if pred.dim() == 4:
        pred = pred.argmax(dim=1)
    
    dices = {}
    valid_classes = 0
    total_dice = 0.0
    
    for cls in range(num_classes):
        pred_mask = (pred == cls).float()
        target_mask = (target == cls).float()
        
        intersection = (pred_mask * target_mask).sum()
        union = pred_mask.sum() + target_mask.sum()
        
        dice = ((2.0 * intersection + smooth) / (union + smooth)).item()
        dices[f"dice_class_{cls}"] = dice
        total_dice += dice
        valid_classes += 1
    
    dices["mean_dice"] = total_dice / valid_classes if valid_classes > 0 else 0.0
    
    return dices


def compute_pixel_accuracy(
    pred: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = -100,
) -> float:
    """Compute pixel-wise accuracy."""
    if pred.dim() == 4:
        pred = pred.argmax(dim=1)
    
    valid_mask = (target != ignore_index)
    correct = ((pred == target) & valid_mask).sum().float()
    total = valid_mask.sum().float()
    
    return (correct / total).item() if total > 0 else 0.0


# =============================================================================
# Training Functions
# =============================================================================

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    scheduler: Optional[_LRScheduler] = None,
    grad_clip: Optional[float] = None,
    use_amp: bool = False,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    log_interval: int = 10,
    epoch: int = 0,
) -> Dict[str, float]:
    """
    Train for one epoch.
    
    Args:
        model: The segmentation model
        dataloader: Training data loader
        criterion: Loss function (can be CombinedLoss or L2SPLoss)
        optimizer: Optimizer
        device: Device to train on
        scheduler: Optional learning rate scheduler (step per batch)
        grad_clip: Optional gradient clipping value
        use_amp: Whether to use automatic mixed precision
        scaler: GradScaler for AMP (created if None and use_amp=True)
        log_interval: How often to log progress
        epoch: Current epoch number (for logging)
    
    Returns:
        Dictionary with training metrics:
            - loss: Average loss
            - pixel_acc: Pixel accuracy
            - mean_iou: Mean IoU
            - mean_dice: Mean Dice
            - lr: Current learning rate
    """
    # Initialize AMP scaler if needed
    if use_amp and scaler is None:
        scaler = torch.cuda.amp.GradScaler()
    
    # Metrics accumulators
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    all_ious = []
    all_dices = []
    num_batches = len(dataloader)
    
    # Check if criterion is L2SPLoss (needs model passed to forward)
    is_l2sp_loss = hasattr(criterion, 'pretrained_names')
    
    # Determine if criterion returns components
    has_components = hasattr(criterion, 'forward') and 'return_components' in criterion.forward.__code__.co_varnames
    loss_components = {}
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=False)
    
    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        
        # Forward pass (with optional AMP)
        if use_amp:
            with torch.cuda.amp.autocast():
                outputs = model(images)
                # Handle DeepLabV3 output format (dict with 'out' key)
                if isinstance(outputs, dict):
                    outputs = outputs['out']
                
                # Compute loss (L2SPLoss needs model argument)
                if is_l2sp_loss:
                    if has_components:
                        loss, components = criterion(outputs, masks, model, return_components=True)
                        for k, v in components.items():
                            loss_components[k] = loss_components.get(k, 0) + v
                    else:
                        loss = criterion(outputs, masks, model)
                else:
                    if has_components:
                        loss, components = criterion(outputs, masks, return_components=True)
                        for k, v in components.items():
                            loss_components[k] = loss_components.get(k, 0) + v
                    else:
                        loss = criterion(outputs, masks)
            
            # Backward pass with scaling
            scaler.scale(loss).backward()
            
            if grad_clip is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            if isinstance(outputs, dict):
                outputs = outputs['out']
            
            # Compute loss (L2SPLoss needs model argument)
            if is_l2sp_loss:
                if has_components:
                    loss, components = criterion(outputs, masks, model, return_components=True)
                    for k, v in components.items():
                        loss_components[k] = loss_components.get(k, 0) + v
                else:
                    loss = criterion(outputs, masks, model)
            else:
                if has_components:
                    loss, components = criterion(outputs, masks, return_components=True)
                    for k, v in components.items():
                        loss_components[k] = loss_components.get(k, 0) + v
                else:
                    loss = criterion(outputs, masks)
            
            loss.backward()
            
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
            optimizer.step()
        
        # Step scheduler if per-batch
        if scheduler is not None:
            scheduler.step()
        
        # Accumulate metrics
        running_loss += loss.item()
        
        with torch.no_grad():
            preds = outputs.argmax(dim=1)
            running_correct += (preds == masks).sum().item()
            running_total += masks.numel()
            
            # Compute IoU and Dice for this batch
            iou_dict = compute_iou(preds, masks, num_classes=outputs.shape[1])
            dice_dict = compute_dice(preds, masks, num_classes=outputs.shape[1])
            all_ious.append(iou_dict['mean_iou'])
            all_dices.append(dice_dict['mean_dice'])
        
        # Update progress bar
        if batch_idx % log_interval == 0:
            current_loss = running_loss / (batch_idx + 1)
            current_acc = running_correct / running_total
            pbar.set_postfix({
                'loss': f'{current_loss:.4f}',
                'acc': f'{current_acc:.4f}',
            })
    
    # Compute final metrics
    avg_loss = running_loss / num_batches
    pixel_acc = running_correct / running_total
    mean_iou = sum(all_ious) / len(all_ious)
    mean_dice = sum(all_dices) / len(all_dices)
    
    # Get current learning rate
    current_lr = optimizer.param_groups[0]['lr']
    
    metrics = {
        'loss': avg_loss,
        'pixel_acc': pixel_acc,
        'mean_iou': mean_iou,
        'mean_dice': mean_dice,
        'lr': current_lr,
    }
    
    # Add loss components if available
    if loss_components:
        for k, v in loss_components.items():
            if isinstance(v, (int, float)):
                metrics[k] = v / num_batches
    
    return metrics


def train_one_epoch_fast(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    epoch: int = 0,
    needs_image=False, 
) -> Dict[str, float]:
    """Fast training - no per-batch metrics."""
    model.train()  # ← ADD THIS
    
    running_loss = 0.0
    num_batches = len(dataloader)
    
    # Check if criterion is L2SPLoss
    is_l2sp_loss = hasattr(criterion, 'pretrained_names')
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=False)
    
    for batch_idx, (images, masks) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        if isinstance(outputs, dict):
            outputs = outputs['out']
        
        if needs_image:
            # Check if criterion is L2SPLoss (needs model too)
            if hasattr(criterion, 'task_loss'):
                # L2SPLoss wrapping BiophysicalPriorLoss
                loss = criterion(outputs, masks, model=model, image=images)
            else:
                # BiophysicalPriorLoss directly
                loss = criterion(outputs, masks, image=images)
        else:
            # Standard loss or L2SPLoss without biophysical
            if hasattr(criterion, 'task_loss'):
                loss = criterion(outputs, masks, model=model)
            else:
                loss = criterion(outputs, masks)

        # # Compute loss
        # if is_l2sp_loss:
        #     loss = criterion(outputs, masks, model)
        # else:
        #     loss = criterion(outputs, masks)
        
        loss.backward()
        optimizer.step()
        
        # Only track loss (no GPU→CPU sync)
        running_loss += loss.item()
        
        if batch_idx % 10 == 0:
            pbar.set_postfix({'loss': f'{running_loss/(batch_idx+1):.4f}'})
    
    # Compute metrics ONCE at the end
    model.eval()
    with torch.no_grad():
        all_preds = []
        all_targets = []
        
        # Collect predictions
        for images, masks in dataloader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            outputs = model(images)
            if isinstance(outputs, dict):
                outputs = outputs['out']
            preds = outputs.argmax(dim=1)
            all_preds.append(preds)
            all_targets.append(masks)
            
            # Stop after ~1000 samples for speed
            if len(all_preds) * images.shape[0] > 1000:
                break
        
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        # Compute metrics once
        iou_dict = compute_iou(all_preds, all_targets, num_classes=2)
        dice_dict = compute_dice(all_preds, all_targets, num_classes=2)
    
    return {
        'loss': running_loss / num_batches,
        'mean_iou': iou_dict['mean_iou'],
        'mean_dice': dice_dict['mean_dice'],
        'lr': optimizer.param_groups[0]['lr'],
    }

@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int = 2,
    epoch: int = 0,
    needs_image=False,
) -> Dict[str, float]:
    """
    Validate for one epoch.
    
    Args:
        model: The segmentation model
        dataloader: Validation data loader
        criterion: Loss function
        device: Device to validate on
        num_classes: Number of segmentation classes
        epoch: Current epoch number (for logging)
    
    Returns:
        Dictionary with validation metrics:
            - loss: Average loss
            - pixel_acc: Pixel accuracy
            - mean_iou: Mean IoU
            - mean_dice: Mean Dice
            - per-class metrics
    """
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    
    # Confusion matrix for per-class metrics
    confusion = torch.zeros(num_classes, num_classes, device=device)
    
    num_batches = len(dataloader)
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Val]", leave=False)
    
    for images, masks in pbar:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        if isinstance(outputs, dict):
            outputs = outputs['out']
        
        if needs_image:
            # Check if criterion is L2SPLoss (needs model too)
            if hasattr(criterion, 'task_loss'):
                # L2SPLoss wrapping BiophysicalPriorLoss
                loss = criterion(outputs, masks, model=model, image=images)
            else:
                # BiophysicalPriorLoss directly
                loss = criterion(outputs, masks, image=images)
        else:
            # Standard loss or L2SPLoss without biophysical
            if hasattr(criterion, 'task_loss'):
                loss = criterion(outputs, masks, model=model)
            else:
                loss = criterion(outputs, masks)

        if isinstance(loss, tuple):
            loss = loss[0]
        
        running_loss += loss.item()
        
        preds = outputs.argmax(dim=1)
        running_correct += (preds == masks).sum().item()
        running_total += masks.numel()
        
        # Update confusion matrix
        for cls in range(num_classes):
            for pred_cls in range(num_classes):
                confusion[cls, pred_cls] += ((masks == cls) & (preds == pred_cls)).sum()
    
    # Compute final metrics
    avg_loss = running_loss / num_batches
    pixel_acc = running_correct / running_total
    
    # Per-class IoU from confusion matrix
    ious = []
    dices = []
    for cls in range(num_classes):
        tp = confusion[cls, cls]
        fp = confusion[:, cls].sum() - tp
        fn = confusion[cls, :].sum() - tp
        
        iou = tp / (tp + fp + fn + 1e-8)
        dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
        
        ious.append(iou.item())
        dices.append(dice.item())
    
    metrics = {
        'loss': avg_loss,
        'pixel_acc': pixel_acc,
        'mean_iou': sum(ious) / len(ious),
        'mean_dice': sum(dices) / len(dices),
    }
    
    # Add per-class metrics
    for cls in range(num_classes):
        metrics[f'iou_class_{cls}'] = ious[cls]
        metrics[f'dice_class_{cls}'] = dices[cls]
    
    return metrics


# =============================================================================
# Full Training Loop
# =============================================================================

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    num_epochs: int = 100,
    scheduler: Optional[_LRScheduler] = None,
    scheduler_step_per_epoch: bool = True,
    grad_clip: Optional[float] = None,
    use_amp: bool = False,
    save_best: bool = True,
    save_path: str = "best_model.pth",
    early_stopping_patience: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Full training loop with validation.
    
    Args:
        model: The segmentation model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to train on
        num_epochs: Number of epochs
        scheduler: Optional learning rate scheduler
        scheduler_step_per_epoch: If True, step scheduler per epoch (else per batch)
        grad_clip: Optional gradient clipping
        use_amp: Use automatic mixed precision
        save_best: Save best model checkpoint
        save_path: Path to save best model
        early_stopping_patience: Stop if val loss doesn't improve for N epochs
        verbose: Print epoch summaries
    
    Returns:
        Dictionary with training history
    """
    model = model.to(device)
    
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    
    history = {
        'train_loss': [], 'val_loss': [],
        'train_iou': [], 'val_iou': [],
        'train_dice': [], 'val_dice': [],
        'lr': [],
    }
    
    best_val_iou = 0.0
    patience_counter = 0
    
    for epoch in range(1, num_epochs + 1):
        start_time = time.time()
        
        # Train
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scheduler=scheduler if not scheduler_step_per_epoch else None,
            grad_clip=grad_clip,
            use_amp=use_amp,
            scaler=scaler,
            epoch=epoch,
        )
        
        # Validate
        val_metrics = validate_one_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=2,
            epoch=epoch,
        )
        
        # Step scheduler if per-epoch
        if scheduler is not None and scheduler_step_per_epoch:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_metrics['loss'])
            else:
                scheduler.step()
        
        # Record history
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['train_iou'].append(train_metrics['mean_iou'])
        history['val_iou'].append(val_metrics['mean_iou'])
        history['train_dice'].append(train_metrics['mean_dice'])
        history['val_dice'].append(val_metrics['mean_dice'])
        history['lr'].append(train_metrics['lr'])
        
        # Save best model
        if val_metrics['mean_iou'] > best_val_iou:
            best_val_iou = val_metrics['mean_iou']
            patience_counter = 0
            if save_best:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_iou': best_val_iou,
                }, save_path)
        else:
            patience_counter += 1
        
        # Logging
        epoch_time = time.time() - start_time
        if verbose:
            print(
                f"Epoch {epoch}/{num_epochs} ({epoch_time:.1f}s) | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val IoU: {val_metrics['mean_iou']:.4f} | "
                f"Val Dice: {val_metrics['mean_dice']:.4f} | "
                f"LR: {train_metrics['lr']:.2e}"
            )
        
        # Early stopping
        if early_stopping_patience and patience_counter >= early_stopping_patience:
            print(f"Early stopping at epoch {epoch}")
            break
    
    return history


