"""
Modular Loss Functions for Semantic Segmentation.

Provides individual loss functions that can be combined with arbitrary weights:
    total_loss = alpha * Loss1 + beta * Loss2 + gamma * Loss3

Each loss is implemented as a callable nn.Module for flexibility.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Callable


# =============================================================================
# Cross Entropy Losses
# =============================================================================

class CrossEntropyLoss(nn.Module):
    """
    Standard Cross Entropy Loss for segmentation.
    
    Args:
        weight: Optional class weights tensor of shape (num_classes,)
        ignore_index: Index to ignore in loss computation (default -100)
    """
    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
    ):
        super().__init__()
        self.weight = weight
        self.ignore_index = ignore_index
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, H, W) class indices
        """
        return F.cross_entropy(
            pred, target,
            weight=self.weight.to(pred.device) if self.weight is not None else None,
            ignore_index=self.ignore_index,
        )


class BinaryCrossEntropyLoss(nn.Module):
    """
    Binary Cross Entropy Loss for binary segmentation.
    
    Args:
        pos_weight: Weight for positive class (useful for imbalanced data)
    """
    def __init__(self, pos_weight: Optional[float] = None):
        super().__init__()
        self.pos_weight = pos_weight
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits where C=2, or (B, 1, H, W)
            target: (B, H, W) binary mask
        """
        if pred.shape[1] == 2:
            # Use class 1 (foreground) logits
            pred = pred[:, 1:2, :, :]
        
        target = target.unsqueeze(1).float()
        
        pos_weight = None
        if self.pos_weight is not None:
            pos_weight = torch.tensor([self.pos_weight], device=pred.device)
        
        return F.binary_cross_entropy_with_logits(pred, target, pos_weight=pos_weight)


# =============================================================================
# Dice Losses
# =============================================================================

class DiceLoss(nn.Module):
    """
    Dice Loss for segmentation.
    
    Dice = 2 * |A ∩ B| / (|A| + |B|)
    Loss = 1 - Dice
    
    Args:
        smooth: Smoothing factor to avoid division by zero
        softmax: Whether to apply softmax to predictions
    """
    def __init__(self, smooth: float = 1.0, softmax: bool = True):
        super().__init__()
        self.smooth = smooth
        self.softmax = softmax
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, H, W) class indices
        """
        num_classes = pred.shape[1]
        
        if self.softmax:
            pred = F.softmax(pred, dim=1)
        
        # One-hot encode target: (B, H, W) -> (B, C, H, W)
        target_one_hot = F.one_hot(target, num_classes)  # (B, H, W, C)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()  # (B, C, H, W)
        
        # Flatten spatial dimensions
        pred_flat = pred.view(pred.shape[0], num_classes, -1)  # (B, C, N)
        target_flat = target_one_hot.view(target_one_hot.shape[0], num_classes, -1)
        
        # Compute Dice per class
        intersection = (pred_flat * target_flat).sum(dim=2)
        union = pred_flat.sum(dim=2) + target_flat.sum(dim=2)
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        # Average over classes and batch
        return 1.0 - dice.mean()


class BinaryDiceLoss(nn.Module):
    """
    Binary Dice Loss for binary segmentation.
    
    Args:
        smooth: Smoothing factor
        sigmoid: Whether to apply sigmoid to predictions
    """
    def __init__(self, smooth: float = 1.0, sigmoid: bool = True):
        super().__init__()
        self.smooth = smooth
        self.sigmoid = sigmoid
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits where C=2, or (B, 1, H, W)
            target: (B, H, W) binary mask
        """
        if pred.shape[1] == 2:
            pred = pred[:, 1, :, :]  # Take foreground class
        else:
            pred = pred.squeeze(1)
        
        if self.sigmoid:
            pred = torch.sigmoid(pred)
        
        pred_flat = pred.view(pred.shape[0], -1)
        target_flat = target.view(target.shape[0], -1).float()
        
        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        
        return 1.0 - dice.mean()


# =============================================================================
# Focal Loss
# =============================================================================

class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL = -alpha * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: Weighting factor for rare class (default 0.25)
        gamma: Focusing parameter (default 2.0)
        reduction: 'mean', 'sum', or 'none'
    """
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, H, W) class indices
        """
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class BinaryFocalLoss(nn.Module):
    """
    Binary Focal Loss for binary segmentation.
    
    Args:
        alpha: Weighting factor for positive class
        gamma: Focusing parameter
    """
    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits where C=2, or (B, 1, H, W)
            target: (B, H, W) binary mask
        """
        if pred.shape[1] == 2:
            pred = pred[:, 1, :, :]
        else:
            pred = pred.squeeze(1)
        
        target = target.float()
        
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-bce)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce
        
        return focal_loss.mean()


# =============================================================================
# IoU / Jaccard Loss
# =============================================================================

class IoULoss(nn.Module):
    """
    IoU (Jaccard) Loss for segmentation.
    
    IoU = |A ∩ B| / |A ∪ B|
    Loss = 1 - IoU
    
    Args:
        smooth: Smoothing factor
        softmax: Whether to apply softmax
    """
    def __init__(self, smooth: float = 1.0, softmax: bool = True):
        super().__init__()
        self.smooth = smooth
        self.softmax = softmax
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, H, W) class indices
        """
        num_classes = pred.shape[1]
        
        if self.softmax:
            pred = F.softmax(pred, dim=1)
        
        target_one_hot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        
        pred_flat = pred.view(pred.shape[0], num_classes, -1)
        target_flat = target_one_hot.view(target_one_hot.shape[0], num_classes, -1)
        
        intersection = (pred_flat * target_flat).sum(dim=2)
        union = pred_flat.sum(dim=2) + target_flat.sum(dim=2) - intersection
        
        iou = (intersection + self.smooth) / (union + self.smooth)
        
        return 1.0 - iou.mean()


class GeneralizedIoULoss(nn.Module):
    """
    Generalized IoU Loss for segmentation.
    
    Extends IoU by penalizing predictions that are spatially far from ground truth.
    Uses the convex hull / bounding region concept adapted for segmentation.
    
    GIoU = IoU - |C \ (A ∪ B)| / |C|
    
    Where C is the smallest enclosing region (bounding box of the union).
    This penalizes predictions that are correct in overlap but spatially scattered.
    
    Args:
        smooth: Smoothing factor
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth
    
    def _get_bounding_box_area(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute the bounding box area for each sample in batch.
        mask: (B, H, W) binary mask
        """
        B, H, W = mask.shape
        areas = []
        
        for b in range(B):
            # Find non-zero positions
            nonzero = torch.nonzero(mask[b], as_tuple=True)
            if len(nonzero[0]) == 0:
                areas.append(torch.tensor(1.0, device=mask.device))  # Avoid div by zero
            else:
                h_min, h_max = nonzero[0].min(), nonzero[0].max()
                w_min, w_max = nonzero[1].min(), nonzero[1].max()
                area = (h_max - h_min + 1) * (w_max - w_min + 1)
                areas.append(area.float())
        
        return torch.stack(areas)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, H, W) class indices
        """
        num_classes = pred.shape[1]
        pred_probs = F.softmax(pred, dim=1)
        
        total_giou_loss = 0.0
        
        for cls in range(num_classes):
            pred_cls = pred_probs[:, cls]  # (B, H, W)
            target_cls = (target == cls).float()  # (B, H, W)
            
            # Standard IoU components
            intersection = (pred_cls * target_cls).sum(dim=(1, 2))
            pred_area = pred_cls.sum(dim=(1, 2))
            target_area = target_cls.sum(dim=(1, 2))
            union = pred_area + target_area - intersection
            
            iou = (intersection + self.smooth) / (union + self.smooth)
            
            # Enclosing region: bounding box of union
            union_mask = ((pred_cls > 0.5) | (target_cls > 0.5)).float()
            enclosing_area = self._get_bounding_box_area(union_mask > 0)
            
            # GIoU penalty: area of enclosing region not covered by union
            giou_penalty = (enclosing_area - union) / (enclosing_area + self.smooth)
            
            giou = iou - giou_penalty
            total_giou_loss = total_giou_loss + (1.0 - giou.mean())
        
        return total_giou_loss / num_classes


class DistanceWeightedIoULoss(nn.Module):
    """
    Distance-Weighted IoU Loss.
    
    Penalizes false positives/negatives more heavily when they are 
    spatially far from the ground truth boundary. This encourages
    predictions to be spatially coherent with the ground truth.
    
    Args:
        smooth: Smoothing factor
        distance_weight: How much to weight by distance (higher = more penalty for far errors)
    """
    def __init__(self, smooth: float = 1.0, distance_weight: float = 1.0):
        super().__init__()
        self.smooth = smooth
        self.distance_weight = distance_weight
    
    def _compute_distance_transform(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Approximate distance transform using iterative dilation.
        mask: (B, H, W) binary mask
        Returns: (B, H, W) distance from boundary
        """
        # Simple approximation: distance from mask boundary
        mask_float = mask.float().unsqueeze(1)  # (B, 1, H, W)
        
        # Detect boundary via dilation - original
        padded = F.pad(mask_float, (1, 1, 1, 1), mode='replicate')
        dilated = F.max_pool2d(padded, kernel_size=3, stride=1)
        
        # Interior points (not on boundary)
        interior = mask_float * (dilated == mask_float).float()
        
        # Approximate distance by iterative erosion
        distance = torch.zeros_like(mask_float)
        current = mask_float.clone()
        
        for d in range(1, 10):  # Max distance of 10
            padded = F.pad(current, (1, 1, 1, 1), mode='constant', value=0)
            eroded = -F.max_pool2d(-padded, kernel_size=3, stride=1)
            still_inside = (eroded > 0.5).float()
            distance = distance + still_inside
            current = eroded
        
        return distance.squeeze(1)
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, H, W) class indices
        """
        pred_probs = F.softmax(pred, dim=1)
        pred_cls = pred_probs[:, 1]  # Foreground class
        target_cls = (target == 1).float()
        
        # Compute distance transform from target boundary
        dist_from_target = self._compute_distance_transform(target == 1)
        dist_from_pred = self._compute_distance_transform(pred_cls > 0.5)
        
        # Weight errors by distance
        # False positives far from target are penalized more
        fp_weight = 1.0 + self.distance_weight * dist_from_target
        # False negatives far from prediction are penalized more  
        fn_weight = 1.0 + self.distance_weight * dist_from_pred
        
        # Weighted intersection and union
        intersection = (pred_cls * target_cls).sum(dim=(1, 2))
        
        # Weighted false positives and false negatives
        fp = (pred_cls * (1 - target_cls) * fp_weight).sum(dim=(1, 2))
        fn = ((1 - pred_cls) * target_cls * fn_weight).sum(dim=(1, 2))
        
        weighted_union = intersection + fp + fn
        
        iou = (intersection + self.smooth) / (weighted_union + self.smooth)
        
        return 1.0 - iou.mean()


# =============================================================================
# Tversky Loss
# =============================================================================

class TverskyLoss(nn.Module):
    """
    Tversky Loss - generalization of Dice with control over FP/FN penalty.
    
    Tversky = TP / (TP + alpha*FP + beta*FN)
    
    - alpha = beta = 0.5 -> Dice Loss
    - alpha = beta = 1.0 -> Jaccard Loss
    - alpha < beta -> Penalize FN more (good for recall)
    - alpha > beta -> Penalize FP more (good for precision)
    
    Args:
        alpha: FP penalty weight
        beta: FN penalty weight
        smooth: Smoothing factor
    """
    def __init__(
        self,
        alpha: float = 0.5,
        beta: float = 0.5,
        smooth: float = 1.0,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, H, W) class indices
        """
        num_classes = pred.shape[1]
        pred = F.softmax(pred, dim=1)
        
        target_one_hot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        
        pred_flat = pred.view(pred.shape[0], num_classes, -1)
        target_flat = target_one_hot.view(target_one_hot.shape[0], num_classes, -1)
        
        # True positives, false positives, false negatives
        tp = (pred_flat * target_flat).sum(dim=2)
        fp = (pred_flat * (1 - target_flat)).sum(dim=2)
        fn = ((1 - pred_flat) * target_flat).sum(dim=2)
        
        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        
        return 1.0 - tversky.mean()


# =============================================================================
# Boundary Loss
# =============================================================================

class BoundaryLoss(nn.Module):
    """
    Boundary Loss to improve edge predictions.
    
    Uses a distance transform to weight the loss near boundaries.
    
    Args:
        theta0: Weight decay for distance transform
    """
    def __init__(self, theta0: float = 3.0):
        super().__init__()
        self.theta0 = theta0
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, H, W) class indices
        """
        # Compute boundary map using Laplacian
        target_float = target.float().unsqueeze(1)
        
        # Simple boundary detection via dilation - erosion
        kernel = torch.ones(1, 1, 3, 3, device=target.device)
        
        # Pad to maintain size
        padded = F.pad(target_float, (1, 1, 1, 1), mode='replicate')
        
        # Max pooling approximates dilation
        dilated = F.max_pool2d(padded, kernel_size=3, stride=1)
        
        # -Max pooling of negated approximates erosion
        eroded = -F.max_pool2d(-padded, kernel_size=3, stride=1)
        
        boundary = (dilated - eroded).squeeze(1)
        
        # Weight the cross entropy loss by boundary proximity
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        
        # Higher weight near boundaries
        boundary_weight = 1.0 + self.theta0 * boundary
        
        return (ce_loss * boundary_weight).mean()


# =============================================================================
# Combined Loss
# =============================================================================

class CombinedLoss(nn.Module):
    """
    Combine multiple losses with arbitrary weights.
    
    Usage:
        loss_fn = CombinedLoss([
            (CrossEntropyLoss(), 1.0),
            (DiceLoss(), 0.5),
            (FocalLoss(), 0.3),
        ])
        
        # Or build dynamically:
        loss_fn = CombinedLoss()
        loss_fn.add_loss(CrossEntropyLoss(), weight=1.0, name="ce")
        loss_fn.add_loss(DiceLoss(), weight=0.5, name="dice")
    
    Args:
        losses: List of (loss_fn, weight) tuples
    """
    def __init__(
        self,
        losses: Optional[List[Tuple[nn.Module, float]]] = None,
    ):
        super().__init__()
        self.losses = nn.ModuleList()
        self.weights = []
        self.names = []
        
        if losses is not None:
            for i, (loss_fn, weight) in enumerate(losses):
                self.add_loss(loss_fn, weight, name=f"loss_{i}")
    
    def add_loss(
        self,
        loss_fn: nn.Module,
        weight: float = 1.0,
        name: Optional[str] = None,
    ) -> None:
        """Add a loss function with its weight."""
        self.losses.append(loss_fn)
        self.weights.append(weight)
        self.names.append(name or f"loss_{len(self.losses)}")
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        return_components: bool = False,
    ) -> torch.Tensor:
        """
        Compute combined loss.
        
        Args:
            pred: (B, C, H, W) predictions
            target: (B, H, W) targets
            return_components: If True, return dict with individual losses
        
        Returns:
            Combined loss value, or (combined_loss, components_dict)
        """
        total_loss = 0.0
        components = {}
        
        for loss_fn, weight, name in zip(self.losses, self.weights, self.names):
            loss_val = loss_fn(pred, target)
            weighted_loss = weight * loss_val
            total_loss = total_loss + weighted_loss
            components[name] = loss_val.item()
        
        if return_components:
            return total_loss, components
        return total_loss
    
    def __repr__(self) -> str:
        lines = ["CombinedLoss("]
        for name, weight, loss_fn in zip(self.names, self.weights, self.losses):
            lines.append(f"  {weight:.2f} * {name}: {loss_fn.__class__.__name__}")
        lines.append(")")
        return "\n".join(lines)


# =============================================================================
# L2-SP Regularization (Starting Point regularization)
# =============================================================================

class L2SPLoss(nn.Module):
    """
    L2-SP: Regularize trainable layers towards their pretrained starting point.
    
    Instead of regularizing towards zero (standard L2), this regularizes
    towards the pretrained weights. This helps prevent catastrophic forgetting
    during fine-tuning.
    
    Only applies to layers that:
    1. Are trainable (requires_grad=True) - checked at forward time
    2. Exist in the pretrained state dict
    
    Loss = task_loss + alpha * Σ ||θ - θ_pretrained||²
    
    Reference: "Explicit Inductive Bias for Transfer Learning with 
               Convolutional Networks" (Li et al., 2018)
    
    Args:
        task_loss: The main task loss function (e.g., CombinedLoss)
        model: Model being fine-tuned
        pretrained_state_dict: Pretrained weights (from get_pretrained_state_dict())
        alpha: Regularization strength (default 0.01)
    
    Usage:
        # Save pretrained weights BEFORE freezing/training
        pretrained_state = get_pretrained_state_dict(model)
        
        # Freeze layers if desired
        setup_finetune_deeplabv3plus(model, freeze_encoder=True)
        
        # Create loss
        criterion = L2SPLoss(
            task_loss=CombinedLoss([...]),
            model=model,
            pretrained_state_dict=pretrained_state,
            alpha=0.01,
        )
        
        # Training loop - pass model to forward
        loss = criterion(pred, target, model)
    """
    def __init__(
        self,
        task_loss: nn.Module,
        model: nn.Module,
        pretrained_state_dict: dict,
        alpha: float = 0.01,
    ):
        super().__init__()
        self.task_loss = task_loss
        self.alpha = alpha
        
        # Store pretrained weights as buffers (moves to correct device automatically)
        # Only store weights that exist in pretrained state
        self.pretrained_names = {}
        for name, param in model.named_parameters():
            if name in pretrained_state_dict:
                buffer_name = name.replace('.', '_')
                self.register_buffer(buffer_name, pretrained_state_dict[name].clone().detach())
                self.pretrained_names[name] = buffer_name
        
        print(f"L2SPLoss: tracking {len(self.pretrained_names)} pretrained layers")
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        model: nn.Module,
        return_components: bool = False,
        image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute task loss + L2-SP regularization.
        
        Args:
            pred: (B, C, H, W) predictions
            target: (B, H, W) targets
            model: The model being trained (needed to check requires_grad)
            return_components: If True, return dict with individual losses
            image: (B, C, H, W) input image (needed for biophysical priors)
        """
        # Compute task loss
        task_loss_val = None
        task_components = {}
        
        if return_components:
            try:
                if image is not None:
                    result = self.task_loss(pred, target, image=image, return_components=True)
                else:
                    result = self.task_loss(pred, target, return_components=True)
                
                if isinstance(result, tuple):
                    task_loss_val, task_components = result
                else:
                    task_loss_val = result
            except TypeError:
                # Fallback if task_loss doesn't support these kwargs
                if image is not None:
                    try:
                        task_loss_val = self.task_loss(pred, target, image=image)
                    except TypeError:
                        task_loss_val = self.task_loss(pred, target)
                else:
                    task_loss_val = self.task_loss(pred, target)
        else:
            # Not requesting components
            if image is not None:
                try:
                    task_loss_val = self.task_loss(pred, target, image=image)
                except TypeError:
                    # task_loss doesn't accept image
                    task_loss_val = self.task_loss(pred, target)
            else:
                task_loss_val = self.task_loss(pred, target)
        
        # Compute L2-SP regularization (only for trainable layers)
        reg_loss = 0.0
        num_regularized = 0
        
        for name, param in model.named_parameters():
            # Only apply to trainable layers that have pretrained weights
            if param.requires_grad and name in self.pretrained_names:
                buffer_name = self.pretrained_names[name]
                pretrained_weight = getattr(self, buffer_name)
                reg_loss = reg_loss + ((param - pretrained_weight) ** 2).sum()
                num_regularized += 1
        
        reg_loss = self.alpha * reg_loss
        total_loss = task_loss_val + reg_loss
        
        if return_components:
            components = {
                'task_loss': task_loss_val.item(),
                'l2sp_reg': reg_loss.item() if isinstance(reg_loss, torch.Tensor) else reg_loss,
                'num_regularized_layers': num_regularized,
            }
            components.update(task_components)
            return total_loss, components
        
        return total_loss

# =============================================================================
# Generalized Dice Loss (handles class imbalance)
# =============================================================================

class GeneralizedDiceLoss(nn.Module):
    """
    Generalized Dice Loss - weights classes inversely by their frequency.
    
    Better handles class imbalance than standard Dice Loss.
    
    GDL = 1 - 2 * Σ(w_c * intersection_c) / Σ(w_c * union_c)
    
    where w_c = 1 / (Σ target_c)² is the class weight.
    
    Reference: "Generalised Dice overlap as a deep learning loss function 
               for highly unbalanced segmentations" (Sudre et al., 2017)
    
    Args:
        smooth: Smoothing factor
        weight_type: How to compute class weights
            - "square": w = 1 / (sum²)  (default, original paper)
            - "simple": w = 1 / sum
            - "uniform": w = 1 (reduces to standard Dice)
    """
    def __init__(
        self,
        smooth: float = 1e-5,
        weight_type: str = "square",
    ):
        super().__init__()
        self.smooth = smooth
        self.weight_type = weight_type
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: (B, C, H, W) logits
            target: (B, H, W) class indices
        """
        num_classes = pred.shape[1]
        pred = F.softmax(pred, dim=1)
        
        target_one_hot = F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()
        
        # Flatten spatial dimensions
        pred_flat = pred.view(pred.shape[0], num_classes, -1)
        target_flat = target_one_hot.view(target_one_hot.shape[0], num_classes, -1)
        
        # Compute class weights based on frequency
        class_sums = target_flat.sum(dim=2) + self.smooth  # (B, C)
        
        if self.weight_type == "square":
            weights = 1.0 / (class_sums ** 2)
        elif self.weight_type == "simple":
            weights = 1.0 / class_sums
        else:  # uniform
            weights = torch.ones_like(class_sums)
        
        # Normalize weights
        weights = weights / weights.sum(dim=1, keepdim=True)
        
        # Weighted intersection and union
        intersection = (pred_flat * target_flat).sum(dim=2)  # (B, C)
        union = pred_flat.sum(dim=2) + target_flat.sum(dim=2)  # (B, C)
        
        weighted_intersection = (weights * intersection).sum(dim=1)
        weighted_union = (weights * union).sum(dim=1)
        
        gdl = 1.0 - (2.0 * weighted_intersection + self.smooth) / (weighted_union + self.smooth)
        
        return gdl.mean()


# =============================================================================
# Convenience function
# =============================================================================

def create_loss(
    loss_type: str = "ce+dice",
    ce_weight: float = 1.0,
    dice_weight: float = 1.0,
    focal_weight: float = 0.0,
    iou_weight: float = 0.0,
    tversky_weight: float = 0.0,
    boundary_weight: float = 0.0,
    class_weights: Optional[torch.Tensor] = None,
    **kwargs,
) -> nn.Module:
    """
    Create a combined loss function with common configurations.
    
    Args:
        loss_type: Preset loss type. Options:
            - "ce": Cross entropy only
            - "dice": Dice loss only
            - "ce+dice": Combined CE and Dice (default)
            - "focal+dice": Combined Focal and Dice
            - "custom": Use individual weight arguments
        ce_weight: Weight for cross entropy loss
        dice_weight: Weight for dice loss
        focal_weight: Weight for focal loss
        iou_weight: Weight for IoU loss
        tversky_weight: Weight for Tversky loss
        boundary_weight: Weight for boundary loss
        class_weights: Optional weights for cross entropy
    
    Returns:
        Loss function (nn.Module)
    """
    presets = {
        "ce": [(CrossEntropyLoss(weight=class_weights), 1.0)],
        "dice": [(DiceLoss(), 1.0)],
        "ce+dice": [
            (CrossEntropyLoss(weight=class_weights), 1.0),
            (DiceLoss(), 1.0),
        ],
        "focal+dice": [
            (FocalLoss(), 1.0),
            (DiceLoss(), 1.0),
        ],
    }
    
    if loss_type in presets:
        return CombinedLoss(presets[loss_type])
    
    # Custom combination
    losses = []
    if ce_weight > 0:
        losses.append((CrossEntropyLoss(weight=class_weights), ce_weight))
    if dice_weight > 0:
        losses.append((DiceLoss(), dice_weight))
    if focal_weight > 0:
        losses.append((FocalLoss(**kwargs), focal_weight))
    if iou_weight > 0:
        losses.append((IoULoss(), iou_weight))
    if tversky_weight > 0:
        losses.append((TverskyLoss(**kwargs), tversky_weight))
    if boundary_weight > 0:
        losses.append((BoundaryLoss(), boundary_weight))
    
    if not losses:
        raise ValueError("At least one loss weight must be > 0")
    
    return CombinedLoss(losses)



class StarShapeLoss(nn.Module):
    """
    Star Shape Prior Loss from Mirikharaji & Hamarneh (MICCAI 2018).
    
    Enforces that predictions are star-shaped w.r.t. a center point.
    For skin lesions, this prevents fragmented or highly concave predictions.
    
    Reference: "Star Shape Prior in Fully Convolutional Networks 
                for Skin Lesion Segmentation"
    
    Args:
        num_directions: Number of radial directions to check (d in paper, default 8)
        num_points: Number of points to check along each ray (m in paper, default 6)
        center_method: How to find center - 'centroid' or 'manual'
    """
    def __init__(
        self,
        num_directions: int = 8,
        num_points: int = 6,
        center_method: str = 'centroid',
    ):
        super().__init__()
        self.num_directions = num_directions
        self.num_points = num_points
        self.center_method = center_method
        
        # Pre-compute angles for d directions
        self.angles = torch.linspace(0, 2 * torch.pi, num_directions + 1)[:-1]
    
    def _find_center(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Find center of each mask in batch.
        
        Args:
            mask: (B, H, W) ground truth binary masks
        
        Returns:
            centers: (B, 2) tensor of (y, x) coordinates
        """
        B, H, W = mask.shape
        centers = torch.zeros(B, 2, device=mask.device)
        
        for b in range(B):
            # Find centroid of foreground pixels
            y_coords, x_coords = torch.where(mask[b] > 0.5)
            if len(y_coords) > 0:
                centers[b, 0] = y_coords.float().mean()
                centers[b, 1] = x_coords.float().mean()
            else:
                # Default to image center if no foreground
                centers[b, 0] = H / 2
                centers[b, 1] = W / 2
        
        return centers
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute star shape loss.
        
        Args:
            pred: (B, 2, H, W) predicted logits
            target: (B, H, W) ground truth masks
        
        Returns:
            Star shape loss value
        """
        B, _, H, W = pred.shape
        
        # Get probabilities for foreground class
        pred_probs = torch.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        target_float = target.float()
        
        # Find centers for each mask in batch
        centers = self._find_center(target)  # (B, 2)
        
        loss = 0.0
        
        for b in range(B):
            cy, cx = centers[b]
            cy, cx = int(cy.item()), int(cx.item())
            
            # For each direction
            for angle in self.angles:
                # Compute direction vector
                dy = torch.sin(angle)
                dx = torch.cos(angle)
                
                # For each point along the ray
                for dist in range(1, self.num_points + 1):
                    # Current point p
                    py = int(cy + dist * dy * min(H, W) / (2 * self.num_points))
                    px = int(cx + dist * dx * min(H, W) / (2 * self.num_points))
                    
                    # Check bounds
                    if not (0 <= py < H and 0 <= px < W):
                        continue
                    
                    # Sample points q between center and p
                    for q_dist in range(1, dist):
                        qy = int(cy + q_dist * dy * min(H, W) / (2 * self.num_points))
                        qx = int(cx + q_dist * dx * min(H, W) / (2 * self.num_points))
                        
                        if not (0 <= qy < H and 0 <= qx < W):
                            continue
                        
                        # B_pq: only penalize if ground truth labels match
                        if target_float[b, py, px] == target_float[b, qy, qx]:
                            # Term from equation (4)
                            term1 = torch.abs(target_float[b, py, px] - pred_probs[b, py, px])
                            term2 = torch.abs(pred_probs[b, py, px] - pred_probs[b, qy, qx])
                            loss += term1 * term2
        
        # Normalize by batch size and number of samples
        num_samples = B * len(self.angles) * self.num_points
        return loss / max(num_samples, 1)


class StarShapeLossFast(nn.Module):
    """
    FASTER version of star shape loss using vectorized operations.
    
    This is still slow, but better than the naive implementation above.
    """
    def __init__(
        self,
        num_directions: int = 8,
        num_points: int = 6,
    ):
        super().__init__()
        self.num_directions = num_directions
        self.num_points = num_points
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute star shape loss with some vectorization.
        
        Args:
            pred: (B, 2, H, W) predicted logits
            target: (B, H, W) ground truth masks
        """
        B, _, H, W = pred.shape
        
        pred_probs = torch.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        
        loss = 0.0
        
        for b in range(B):
            # Find centroid
            y_coords, x_coords = torch.where(target[b] > 0.5)
            if len(y_coords) == 0:
                continue
            
            cy = y_coords.float().mean().int().item()
            cx = x_coords.float().mean().int().item()
            
            # Sample rays
            angles = torch.linspace(0, 2 * torch.pi, self.num_directions + 1)[:-1]
            
            for angle in angles:
                dy = torch.sin(angle).item()
                dx = torch.cos(angle).item()
                
                # Collect points along ray
                ray_y = []
                ray_x = []
                
                for dist in range(1, self.num_points + 1):
                    py = int(cy + dist * dy * min(H, W) / (2 * self.num_points))
                    px = int(cx + dist * dx * min(H, W) / (2 * self.num_points))
                    
                    if 0 <= py < H and 0 <= px < W:
                        ray_y.append(py)
                        ray_x.append(px)
                
                if len(ray_y) < 2:
                    continue
                
                # Get predictions along ray
                ray_preds = pred_probs[b, ray_y, ray_x]  # (num_valid_points,)
                ray_targets = target[b, ray_y, ray_x].float()
                
                # Penalize non-monotonic predictions along ray
                for i in range(len(ray_y) - 1):
                    for j in range(i + 1, len(ray_y)):
                        if ray_targets[i] == ray_targets[j]:
                            term1 = torch.abs(ray_targets[i] - ray_preds[i])
                            term2 = torch.abs(ray_preds[i] - ray_preds[j])
                            loss += term1 * term2
        
        return loss / (B * self.num_directions)




"""
Additional Loss Functions for Skin Lesion Segmentation.

Includes biophysically-motivated priors:
    1. EdgeAwareGradientLoss - Align boundaries with image gradients
    2. SizeAspectRatioLoss - Penalize implausible lesion sizes/shapes
    3. IntensityContrastLoss - Ensure contrast between lesion and skin
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# =============================================================================
# Edge-Aware Gradient-Aligned Boundary Loss
# =============================================================================

class EdgeAwareGradientLoss(nn.Module):
    """
    Edge-Aware Gradient-Aligned Boundary Loss.
    
    Penalizes segmentation errors more heavily near strong image gradients,
    encouraging predicted lesion borders to align with true intensity edges.
    
    The loss computes image gradients using Sobel operators and weights
    the segmentation error by gradient magnitude. This ensures that:
    1. Boundary predictions align with actual intensity discontinuities
    2. Errors in high-gradient regions are penalized more
    3. The model learns to respect natural image edges
    
    Loss = Σ w(x,y) * |pred(x,y) - target(x,y)|
    
    where w(x,y) = 1 + λ * ||∇I(x,y)|| is the gradient-based weight.
    
    Args:
        lambda_grad: Weight for gradient magnitude (higher = more edge focus)
        normalize_gradient: Whether to normalize gradient to [0, 1]
        edge_threshold: Minimum gradient magnitude to consider as edge
        use_soft_boundary: If True, also penalize predictions near GT boundary
    """
    def __init__(
        self,
        lambda_grad: float = 2.0,
        normalize_gradient: bool = True,
        edge_threshold: float = 0.0,
        use_soft_boundary: bool = True,
    ):
        super().__init__()
        self.lambda_grad = lambda_grad
        self.normalize_gradient = normalize_gradient
        self.edge_threshold = edge_threshold
        self.use_soft_boundary = use_soft_boundary
        
        # Sobel kernels for gradient computation
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0,  0,  0],
            [1,  2,  1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
    
    def _compute_gradient_magnitude(self, image: torch.Tensor) -> torch.Tensor:
        """
        Compute gradient magnitude using Sobel operators.
        
        Args:
            image: (B, C, H, W) input image
        
        Returns:
            grad_mag: (B, 1, H, W) gradient magnitude
        """
        # Convert to grayscale if RGB
        if image.shape[1] == 3:
            # Standard luminance weights
            gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        else:
            gray = image[:, 0:1]
        
        # Compute gradients
        grad_x = F.conv2d(gray, self.sobel_x, padding=1)
        grad_y = F.conv2d(gray, self.sobel_y, padding=1)
        
        # Gradient magnitude
        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        
        if self.normalize_gradient:
            # Normalize per-image to [0, 1]
            B = grad_mag.shape[0]
            grad_mag_flat = grad_mag.view(B, -1)
            min_val = grad_mag_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
            max_val = grad_mag_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
            grad_mag = (grad_mag - min_val) / (max_val - min_val + 1e-8)
        
        # Apply threshold
        if self.edge_threshold > 0:
            grad_mag = torch.where(
                grad_mag > self.edge_threshold,
                grad_mag,
                torch.zeros_like(grad_mag)
            )
        
        return grad_mag
    
    def _compute_boundary_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute boundary region of a mask using morphological operations.
        
        Args:
            mask: (B, H, W) binary mask
        
        Returns:
            boundary: (B, 1, H, W) boundary mask
        """
        mask_float = mask.float().unsqueeze(1)  # (B, 1, H, W)
        
        # Dilation
        padded = F.pad(mask_float, (1, 1, 1, 1), mode='replicate')
        dilated = F.max_pool2d(padded, kernel_size=3, stride=1)
        
        # Erosion
        eroded = -F.max_pool2d(-padded, kernel_size=3, stride=1)
        
        # Boundary = dilation - erosion
        boundary = dilated - eroded
        
        return boundary
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute edge-aware gradient-aligned loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
            image: (B, C, H, W) original input image (required for gradient)
        
        Returns:
            Loss value
        """
        if image is None:
            raise ValueError("EdgeAwareGradientLoss requires the input image. "
                           "Pass image=x when calling the loss.")
        
        B, C, H, W = pred.shape
        
        # Get prediction probabilities
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W) foreground prob
        target_float = target.float()
        
        # Compute image gradient magnitude
        grad_mag = self._compute_gradient_magnitude(image)  # (B, 1, H, W)
        grad_mag = grad_mag.squeeze(1)  # (B, H, W)
        
        # Compute weights: higher weight near strong gradients
        weights = 1.0 + self.lambda_grad * grad_mag
        
        # Optionally add boundary-aware weighting
        if self.use_soft_boundary:
            gt_boundary = self._compute_boundary_mask(target).squeeze(1)
            weights = weights + gt_boundary
        
        # Weighted pixel-wise loss
        pixel_loss = torch.abs(pred_probs - target_float)
        weighted_loss = weights * pixel_loss
        
        return weighted_loss.mean()


class GradientAlignmentLoss(nn.Module):
    """
    Gradient Alignment Loss - encourages prediction gradients to match image gradients.
    
    This loss explicitly encourages the predicted segmentation boundary to
    align with the image gradient direction, not just magnitude.
    
    Measures cosine similarity between:
    - Gradient of predicted probability map
    - Gradient of input image intensity
    
    Args:
        lambda_align: Weight for alignment term
        boundary_only: If True, only compute near GT boundaries
    """
    def __init__(
        self,
        lambda_align: float = 1.0,
        boundary_only: bool = True,
    ):
        super().__init__()
        self.lambda_align = lambda_align
        self.boundary_only = boundary_only
        
        # Sobel kernels
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0,  0,  0],
            [1,  2,  1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
    
    def _compute_gradients(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute x and y gradients."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.shape[1] == 3:
            x = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        
        grad_x = F.conv2d(x, self.sobel_x, padding=1)
        grad_y = F.conv2d(x, self.sobel_y, padding=1)
        
        return grad_x.squeeze(1), grad_y.squeeze(1)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute gradient alignment loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
            image: (B, C, H, W) original input image
        """
        if image is None:
            raise ValueError("GradientAlignmentLoss requires the input image.")
        
        # Get prediction probabilities
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        
        # Compute gradients of prediction and image
        pred_grad_x, pred_grad_y = self._compute_gradients(pred_probs)
        img_grad_x, img_grad_y = self._compute_gradients(image)
        
        # Compute gradient magnitudes
        pred_mag = torch.sqrt(pred_grad_x ** 2 + pred_grad_y ** 2 + 1e-8)
        img_mag = torch.sqrt(img_grad_x ** 2 + img_grad_y ** 2 + 1e-8)
        
        # Cosine similarity between gradient directions
        dot_product = pred_grad_x * img_grad_x + pred_grad_y * img_grad_y
        cosine_sim = dot_product / (pred_mag * img_mag + 1e-8)
        
        # We want gradients to be aligned (cosine = 1) or anti-aligned (cosine = -1)
        # Both indicate boundary alignment, so use |cosine|
        alignment = torch.abs(cosine_sim)
        
        # Only consider regions with significant image gradient
        gradient_mask = (img_mag > img_mag.mean()).float()
        
        if self.boundary_only:
            # Compute boundary region
            target_float = target.float().unsqueeze(1)
            padded = F.pad(target_float, (2, 2, 2, 2), mode='replicate')
            dilated = F.max_pool2d(padded, kernel_size=5, stride=1)
            eroded = -F.max_pool2d(-padded, kernel_size=5, stride=1)
            boundary = (dilated - eroded).squeeze(1)
            gradient_mask = gradient_mask * boundary
        
        # Loss: penalize misalignment (1 - |cosine|)
        misalignment = (1.0 - alignment) * gradient_mask
        
        # Normalize by number of edge pixels
        num_edge_pixels = gradient_mask.sum() + 1e-8
        
        return self.lambda_align * misalignment.sum() / num_edge_pixels


# =============================================================================
# Size and Aspect Ratio Constraint Loss
# =============================================================================

class SizeAspectRatioLoss(nn.Module):
    """
    Size and Aspect Ratio Constraint Loss.
    
    Regularizes predicted masks using size and shape statistics from training
    data, penalizing lesions that are implausibly large/small or have 
    unrealistic aspect ratios.
    
    Uses Gaussian priors based on training statistics:
    - Size prior: penalizes deviation from expected lesion size
    - Aspect ratio prior: penalizes deviation from expected shape
    
    The loss allows learned or preset statistics:
    - If stats provided: use directly
    - If not: compute from target masks during training
    
    Args:
        size_mean: Expected lesion size as fraction of image (default 0.15)
        size_std: Standard deviation of size prior (default 0.10)
        aspect_mean: Expected aspect ratio (width/height, default 1.0)
        aspect_std: Standard deviation of aspect ratio (default 0.3)
        lambda_size: Weight for size constraint
        lambda_aspect: Weight for aspect ratio constraint
        min_size: Minimum allowed size (fraction of image)
        max_size: Maximum allowed size (fraction of image)
        use_log_aspect: Use log-space for aspect ratio (more symmetric)
    """
    def __init__(
        self,
        size_mean: float = 0.15,
        size_std: float = 0.10,
        aspect_mean: float = 1.0,
        aspect_std: float = 0.3,
        lambda_size: float = 1.0,
        lambda_aspect: float = 1.0,
        min_size: float = 0.01,
        max_size: float = 0.80,
        use_log_aspect: bool = True,
    ):
        super().__init__()
        self.size_mean = size_mean
        self.size_std = size_std
        self.aspect_mean = aspect_mean
        self.aspect_std = aspect_std
        self.lambda_size = lambda_size
        self.lambda_aspect = lambda_aspect
        self.min_size = min_size
        self.max_size = max_size
        self.use_log_aspect = use_log_aspect
        
        # If using log aspect ratio, convert mean
        if use_log_aspect:
            self.log_aspect_mean = torch.log(torch.tensor(aspect_mean))
    
    def _compute_mask_properties(
        self,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute size and aspect ratio of predicted masks.
        
        Args:
            mask: (B, H, W) probability or binary mask
        
        Returns:
            sizes: (B,) size as fraction of image
            aspect_ratios: (B,) width/height of bounding box
        """
        B, H, W = mask.shape
        total_pixels = H * W
        
        sizes = []
        aspect_ratios = []
        
        for b in range(B):
            # Threshold to binary
            binary = (mask[b] > 0.5).float()
            
            # Size: fraction of image
            size = binary.sum() / total_pixels
            sizes.append(size)
            
            # Aspect ratio from bounding box
            nonzero = torch.nonzero(binary, as_tuple=True)
            if len(nonzero[0]) > 0:
                h_min, h_max = nonzero[0].min(), nonzero[0].max()
                w_min, w_max = nonzero[1].min(), nonzero[1].max()
                height = (h_max - h_min + 1).float()
                width = (w_max - w_min + 1).float()
                aspect = width / (height + 1e-8)
            else:
                aspect = torch.tensor(1.0, device=mask.device)
            
            aspect_ratios.append(aspect)
        
        return torch.stack(sizes), torch.stack(aspect_ratios)
    
    def _gaussian_penalty(
        self,
        x: torch.Tensor,
        mean: float,
        std: float,
    ) -> torch.Tensor:
        """Compute Gaussian negative log-likelihood penalty."""
        return ((x - mean) ** 2) / (2 * std ** 2)
    
    def _hard_size_penalty(
        self,
        size: torch.Tensor,
    ) -> torch.Tensor:
        """Hard penalty for sizes outside allowed range."""
        penalty = torch.zeros_like(size)
        
        # Penalize too small
        too_small = size < self.min_size
        penalty = penalty + too_small.float() * ((self.min_size - size) ** 2) * 100
        
        # Penalize too large
        too_large = size > self.max_size
        penalty = penalty + too_large.float() * ((size - self.max_size) ** 2) * 100
        
        return penalty
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute size and aspect ratio constraint loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks (used for reference)
        
        Returns:
            Loss value
        """
        # Get prediction probabilities
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        
        # Compute mask properties
        pred_sizes, pred_aspects = self._compute_mask_properties(pred_probs)
        
        # Size penalty (Gaussian + hard bounds)
        size_loss = self._gaussian_penalty(pred_sizes, self.size_mean, self.size_std)
        size_loss = size_loss + self._hard_size_penalty(pred_sizes)
        
        # Aspect ratio penalty
        if self.use_log_aspect:
            log_aspects = torch.log(pred_aspects + 1e-8)
            aspect_loss = self._gaussian_penalty(
                log_aspects,
                self.log_aspect_mean.item(),
                self.aspect_std
            )
        else:
            aspect_loss = self._gaussian_penalty(
                pred_aspects,
                self.aspect_mean,
                self.aspect_std
            )
        
        total_loss = self.lambda_size * size_loss.mean() + \
                     self.lambda_aspect * aspect_loss.mean()
        
        return total_loss


class AdaptiveSizeAspectRatioLoss(nn.Module):
    """
    Adaptive Size/Aspect Ratio Loss that learns statistics from data.
    
    Maintains running estimates of size and aspect ratio distributions
    from the training data, using them as soft constraints.
    
    Args:
        momentum: Momentum for running statistics (default 0.1)
        lambda_size: Weight for size constraint
        lambda_aspect: Weight for aspect ratio constraint
        warmup_batches: Number of batches before applying loss
    """
    def __init__(
        self,
        momentum: float = 0.1,
        lambda_size: float = 0.5,
        lambda_aspect: float = 0.5,
        warmup_batches: int = 100,
    ):
        super().__init__()
        self.momentum = momentum
        self.lambda_size = lambda_size
        self.lambda_aspect = lambda_aspect
        self.warmup_batches = warmup_batches
        
        # Running statistics (will be updated during training)
        self.register_buffer('running_size_mean', torch.tensor(0.15))
        self.register_buffer('running_size_std', torch.tensor(0.10))
        self.register_buffer('running_aspect_mean', torch.tensor(0.0))  # log space
        self.register_buffer('running_aspect_std', torch.tensor(0.3))
        self.register_buffer('batch_count', torch.tensor(0))
    
    def _update_statistics(self, target: torch.Tensor):
        """Update running statistics from target masks."""
        B, H, W = target.shape
        total_pixels = H * W
        
        sizes = []
        log_aspects = []
        
        for b in range(B):
            binary = (target[b] > 0.5).float()
            
            # Size
            size = binary.sum() / total_pixels
            if size > 0:
                sizes.append(size)
            
            # Aspect ratio
            nonzero = torch.nonzero(binary, as_tuple=True)
            if len(nonzero[0]) > 0:
                h_min, h_max = nonzero[0].min(), nonzero[0].max()
                w_min, w_max = nonzero[1].min(), nonzero[1].max()
                height = (h_max - h_min + 1).float()
                width = (w_max - w_min + 1).float()
                aspect = width / (height + 1e-8)
                log_aspects.append(torch.log(aspect + 1e-8))
        
        if len(sizes) > 0:
            batch_size_mean = torch.stack(sizes).mean()
            batch_size_std = torch.stack(sizes).std() + 1e-8
            
            self.running_size_mean = (1 - self.momentum) * self.running_size_mean + \
                                     self.momentum * batch_size_mean
            self.running_size_std = (1 - self.momentum) * self.running_size_std + \
                                    self.momentum * batch_size_std
        
        if len(log_aspects) > 0:
            batch_aspect_mean = torch.stack(log_aspects).mean()
            batch_aspect_std = torch.stack(log_aspects).std() + 1e-8
            
            self.running_aspect_mean = (1 - self.momentum) * self.running_aspect_mean + \
                                       self.momentum * batch_aspect_mean
            self.running_aspect_std = (1 - self.momentum) * self.running_aspect_std + \
                                      self.momentum * batch_aspect_std
        
        self.batch_count += 1
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute adaptive size and aspect ratio loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
        """
        # Update statistics during training
        if self.training:
            self._update_statistics(target)
        
        # Skip loss during warmup
        if self.batch_count < self.warmup_batches:
            return torch.tensor(0.0, device=pred.device)
        
        # Get prediction probabilities
        pred_probs = F.softmax(pred, dim=1)[:, 1]
        B, H, W = pred_probs.shape
        total_pixels = H * W
        
        size_losses = []
        aspect_losses = []
        
        for b in range(B):
            binary = (pred_probs[b] > 0.5).float()
            
            # Size loss
            size = binary.sum() / total_pixels
            size_loss = ((size - self.running_size_mean) ** 2) / \
                       (2 * self.running_size_std ** 2 + 1e-8)
            size_losses.append(size_loss)
            
            # Aspect ratio loss
            nonzero = torch.nonzero(binary, as_tuple=True)
            if len(nonzero[0]) > 0:
                h_min, h_max = nonzero[0].min(), nonzero[0].max()
                w_min, w_max = nonzero[1].min(), nonzero[1].max()
                height = (h_max - h_min + 1).float()
                width = (w_max - w_min + 1).float()
                log_aspect = torch.log(width / (height + 1e-8) + 1e-8)
                
                aspect_loss = ((log_aspect - self.running_aspect_mean) ** 2) / \
                             (2 * self.running_aspect_std ** 2 + 1e-8)
            else:
                aspect_loss = torch.tensor(0.0, device=pred.device)
            
            aspect_losses.append(aspect_loss)
        
        total_loss = self.lambda_size * torch.stack(size_losses).mean() + \
                     self.lambda_aspect * torch.stack(aspect_losses).mean()
        
        return total_loss


# =============================================================================
# Intensity Contrast Constraint Loss
# =============================================================================

class IntensityContrastLoss(nn.Module):
    """
    Intensity Contrast Constraint Loss.
    
    Discourages masks where the mean intensity inside vs. outside the lesion
    is too similar. Skin lesions typically have different intensity/color
    from surrounding healthy skin.
    
    The loss penalizes predictions where the contrast between lesion interior
    and surrounding skin is below a threshold, encouraging the model to
    segment regions that are genuinely different.
    
    Loss = max(0, margin - |μ_inside - μ_outside|)
    
    Args:
        margin: Minimum required contrast (normalized, default 0.1)
        lambda_contrast: Weight for contrast loss
        use_all_channels: Whether to average across color channels
        contrast_type: 'absolute' (difference) or 'relative' (ratio)
    """
    def __init__(
        self,
        margin: float = 0.1,
        lambda_contrast: float = 1.0,
        use_all_channels: bool = True,
        contrast_type: str = 'absolute',
    ):
        super().__init__()
        self.margin = margin
        self.lambda_contrast = lambda_contrast
        self.use_all_channels = use_all_channels
        self.contrast_type = contrast_type
    
    def _compute_region_means(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute mean intensity inside and outside mask.
        
        Args:
            image: (B, C, H, W) input image
            mask: (B, H, W) probability mask
        
        Returns:
            inside_mean: (B,) or (B, C) mean intensity inside mask
            outside_mean: (B,) or (B, C) mean intensity outside mask
        """
        B, C, H, W = image.shape
        
        # Expand mask to match image channels
        mask_expanded = mask.unsqueeze(1)  # (B, 1, H, W)
        
        # Soft weighting using probability mask
        inside_sum = (image * mask_expanded).sum(dim=(2, 3))  # (B, C)
        inside_count = mask.sum(dim=(1, 2)).unsqueeze(1) + 1e-8  # (B, 1)
        inside_mean = inside_sum / inside_count  # (B, C)
        
        outside_mask = 1.0 - mask_expanded
        outside_sum = (image * outside_mask).sum(dim=(2, 3))
        outside_count = outside_mask.sum(dim=(2, 3)).mean(dim=1, keepdim=True) + 1e-8
        outside_mean = outside_sum / outside_count
        
        if self.use_all_channels:
            # Average across channels
            inside_mean = inside_mean.mean(dim=1)  # (B,)
            outside_mean = outside_mean.mean(dim=1)  # (B,)
        
        return inside_mean, outside_mean
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute intensity contrast loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
            image: (B, C, H, W) original input image (required)
        
        Returns:
            Loss value
        """
        if image is None:
            raise ValueError("IntensityContrastLoss requires the input image.")
        
        # Get prediction probabilities
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        
        # Compute region means
        inside_mean, outside_mean = self._compute_region_means(image, pred_probs)
        
        # Compute contrast
        if self.contrast_type == 'absolute':
            contrast = torch.abs(inside_mean - outside_mean)
        else:  # relative
            contrast = torch.abs(inside_mean - outside_mean) / \
                      (torch.max(inside_mean, outside_mean) + 1e-8)
        
        # Margin loss: penalize if contrast is below margin
        loss = F.relu(self.margin - contrast)
        
        return self.lambda_contrast * loss.mean()


class MultiScaleContrastLoss(nn.Module):
    """
    Multi-Scale Intensity Contrast Loss.
    
    Computes contrast at multiple scales by considering local neighborhoods
    around the lesion boundary, not just global inside/outside.
    
    This helps ensure that the lesion boundary is placed at locations
    of maximum local contrast.
    
    Args:
        scales: List of neighborhood sizes (in pixels)
        margin: Minimum required contrast
        lambda_contrast: Weight for contrast loss
    """
    def __init__(
        self,
        scales: Tuple[int, ...] = (5, 11, 21),
        margin: float = 0.1,
        lambda_contrast: float = 1.0,
    ):
        super().__init__()
        self.scales = scales
        self.margin = margin
        self.lambda_contrast = lambda_contrast
    
    def _compute_boundary_contrast(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        neighborhood_size: int,
    ) -> torch.Tensor:
        """
        Compute contrast in local neighborhoods around boundary.
        
        Args:
            image: (B, C, H, W) input image (grayscale or will be converted)
            mask: (B, H, W) binary or probability mask
            neighborhood_size: Size of local neighborhood
        
        Returns:
            contrast: (B,) local boundary contrast
        """
        if image.shape[1] == 3:
            gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        else:
            gray = image[:, 0:1]
        
        # Detect boundary
        mask_float = mask.float().unsqueeze(1)
        pad = neighborhood_size // 2
        padded = F.pad(mask_float, (pad, pad, pad, pad), mode='replicate')
        dilated = F.max_pool2d(padded, kernel_size=neighborhood_size, stride=1)
        eroded = -F.max_pool2d(-padded, kernel_size=neighborhood_size, stride=1)
        boundary = (dilated - eroded)  # (B, 1, H, W)
        
        # Inner and outer regions near boundary
        inner_ring = mask_float * boundary
        outer_ring = (1 - mask_float) * boundary
        
        # Mean intensities in each ring
        inner_sum = (gray * inner_ring).sum(dim=(2, 3))
        inner_count = inner_ring.sum(dim=(2, 3)) + 1e-8
        inner_mean = inner_sum / inner_count
        
        outer_sum = (gray * outer_ring).sum(dim=(2, 3))
        outer_count = outer_ring.sum(dim=(2, 3)) + 1e-8
        outer_mean = outer_sum / outer_count
        
        contrast = torch.abs(inner_mean - outer_mean).squeeze(1)
        
        return contrast
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute multi-scale contrast loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
            image: (B, C, H, W) original input image
        """
        if image is None:
            raise ValueError("MultiScaleContrastLoss requires the input image.")
        
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        
        # Compute contrast at each scale
        total_loss = 0.0
        for scale in self.scales:
            contrast = self._compute_boundary_contrast(image, pred_probs, scale)
            scale_loss = F.relu(self.margin - contrast)
            total_loss = total_loss + scale_loss.mean()
        
        return self.lambda_contrast * total_loss / len(self.scales)


class ColorContrastLoss(nn.Module):
    """
    Color Contrast Loss in LAB color space.
    
    Skin lesions often differ from healthy skin in color, not just intensity.
    This loss operates in LAB color space where perceptual color differences
    are more meaningful.
    
    Args:
        margin_l: Minimum contrast in L (lightness) channel
        margin_ab: Minimum contrast in a,b (color) channels
        lambda_l: Weight for lightness contrast
        lambda_ab: Weight for color contrast
    """
    def __init__(
        self,
        margin_l: float = 0.1,
        margin_ab: float = 0.05,
        lambda_l: float = 1.0,
        lambda_ab: float = 0.5,
    ):
        super().__init__()
        self.margin_l = margin_l
        self.margin_ab = margin_ab
        self.lambda_l = lambda_l
        self.lambda_ab = lambda_ab
    
    def _rgb_to_lab_approx(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        Approximate RGB to LAB conversion.
        
        This is a simplified approximation suitable for relative comparisons.
        For exact conversion, use skimage or opencv.
        
        Args:
            rgb: (B, 3, H, W) RGB image in [0, 1]
        
        Returns:
            lab: (B, 3, H, W) approximate LAB representation
        """
        # Simple approximation: L from luminance, a/b from color differences
        L = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        a = rgb[:, 0:1] - rgb[:, 1:2]  # R - G (rough approximation)
        b = rgb[:, 1:2] - rgb[:, 2:3]  # G - B (rough approximation)
        
        return torch.cat([L, a, b], dim=1)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute color contrast loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
            image: (B, 3, H, W) RGB input image
        """
        if image is None:
            raise ValueError("ColorContrastLoss requires the input image.")
        
        if image.shape[1] != 3:
            raise ValueError("ColorContrastLoss requires RGB image (3 channels).")
        
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        
        # Convert to LAB-like space
        lab = self._rgb_to_lab_approx(image)
        
        # Compute means inside and outside
        mask = pred_probs.unsqueeze(1)  # (B, 1, H, W)
        
        inside_sum = (lab * mask).sum(dim=(2, 3))
        inside_count = mask.sum(dim=(2, 3)) + 1e-8
        inside_mean = inside_sum / inside_count  # (B, 3)
        
        outside_mask = 1.0 - mask
        outside_sum = (lab * outside_mask).sum(dim=(2, 3))
        outside_count = outside_mask.sum(dim=(2, 3)) + 1e-8
        outside_mean = outside_sum / outside_count  # (B, 3)
        
        # Contrast for each channel
        contrast = torch.abs(inside_mean - outside_mean)  # (B, 3)
        
        # Margin losses
        l_loss = F.relu(self.margin_l - contrast[:, 0])
        ab_loss = F.relu(self.margin_ab - contrast[:, 1:].mean(dim=1))
        
        total_loss = self.lambda_l * l_loss.mean() + self.lambda_ab * ab_loss.mean()
        
        return total_loss


# =============================================================================
# Combined Biophysical Prior Loss
# =============================================================================
"""
Additional Loss Functions for Skin Lesion Segmentation.

Includes biophysically-motivated priors:
    1. EdgeAwareGradientLoss - Align boundaries with image gradients
    2. SizeAspectRatioLoss - Penalize implausible lesion sizes/shapes
    3. IntensityContrastLoss - Ensure contrast between lesion and skin
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


# =============================================================================
# Edge-Aware Gradient-Aligned Boundary Loss
# =============================================================================

class EdgeAwareGradientLoss(nn.Module):
    """
    Edge-Aware Gradient-Aligned Boundary Loss.
    
    Penalizes segmentation errors more heavily near strong image gradients,
    encouraging predicted lesion borders to align with true intensity edges.
    
    The loss computes image gradients using Sobel operators and weights
    the segmentation error by gradient magnitude. This ensures that:
    1. Boundary predictions align with actual intensity discontinuities
    2. Errors in high-gradient regions are penalized more
    3. The model learns to respect natural image edges
    
    Loss = Σ w(x,y) * |pred(x,y) - target(x,y)|
    
    where w(x,y) = 1 + λ * ||∇I(x,y)|| is the gradient-based weight.
    
    Args:
        lambda_grad: Weight for gradient magnitude (higher = more edge focus)
        normalize_gradient: Whether to normalize gradient to [0, 1]
        edge_threshold: Minimum gradient magnitude to consider as edge
        use_soft_boundary: If True, also penalize predictions near GT boundary
    """
    def __init__(
        self,
        lambda_grad: float = 2.0,
        normalize_gradient: bool = True,
        edge_threshold: float = 0.0,
        use_soft_boundary: bool = True,
    ):
        super().__init__()
        self.lambda_grad = lambda_grad
        self.normalize_gradient = normalize_gradient
        self.edge_threshold = edge_threshold
        self.use_soft_boundary = use_soft_boundary
        
        # Sobel kernels for gradient computation
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0,  0,  0],
            [1,  2,  1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
    
    def _compute_gradient_magnitude(self, image: torch.Tensor) -> torch.Tensor:
        """
        Compute gradient magnitude using Sobel operators.
        
        Args:
            image: (B, C, H, W) input image
        
        Returns:
            grad_mag: (B, 1, H, W) gradient magnitude
        """
        # Convert to grayscale if RGB
        if image.shape[1] == 3:
            # Standard luminance weights
            gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        else:
            gray = image[:, 0:1]
        
        # Compute gradients
        grad_x = F.conv2d(gray, self.sobel_x, padding=1)
        grad_y = F.conv2d(gray, self.sobel_y, padding=1)
        
        # Gradient magnitude
        grad_mag = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-8)
        
        if self.normalize_gradient:
            # Normalize per-image to [0, 1]
            B = grad_mag.shape[0]
            grad_mag_flat = grad_mag.view(B, -1)
            min_val = grad_mag_flat.min(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
            max_val = grad_mag_flat.max(dim=1, keepdim=True)[0].view(B, 1, 1, 1)
            grad_mag = (grad_mag - min_val) / (max_val - min_val + 1e-8)
        
        # Apply threshold
        if self.edge_threshold > 0:
            grad_mag = torch.where(
                grad_mag > self.edge_threshold,
                grad_mag,
                torch.zeros_like(grad_mag)
            )
        
        return grad_mag
    
    def _compute_boundary_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute boundary region of a mask using morphological operations.
        
        Args:
            mask: (B, H, W) binary mask
        
        Returns:
            boundary: (B, 1, H, W) boundary mask
        """
        mask_float = mask.float().unsqueeze(1)  # (B, 1, H, W)
        
        # Dilation
        padded = F.pad(mask_float, (1, 1, 1, 1), mode='replicate')
        dilated = F.max_pool2d(padded, kernel_size=3, stride=1)
        
        # Erosion
        eroded = -F.max_pool2d(-padded, kernel_size=3, stride=1)
        
        # Boundary = dilation - erosion
        boundary = dilated - eroded
        
        return boundary
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute edge-aware gradient-aligned loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
            image: (B, C, H, W) original input image (required for gradient)
        
        Returns:
            Loss value
        """
        if image is None:
            raise ValueError("EdgeAwareGradientLoss requires the input image. "
                           "Pass image=x when calling the loss.")
        
        B, C, H, W = pred.shape
        
        # Get prediction probabilities
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W) foreground prob
        target_float = target.float()
        
        # Compute image gradient magnitude
        grad_mag = self._compute_gradient_magnitude(image)  # (B, 1, H, W)
        grad_mag = grad_mag.squeeze(1)  # (B, H, W)
        
        # Compute weights: higher weight near strong gradients
        weights = 1.0 + self.lambda_grad * grad_mag
        
        # Optionally add boundary-aware weighting
        if self.use_soft_boundary:
            gt_boundary = self._compute_boundary_mask(target).squeeze(1)
            weights = weights + gt_boundary
        
        # Weighted pixel-wise loss
        pixel_loss = torch.abs(pred_probs - target_float)
        weighted_loss = weights * pixel_loss
        
        return weighted_loss.mean()


class GradientAlignmentLoss(nn.Module):
    """
    Gradient Alignment Loss - encourages prediction gradients to match image gradients.
    
    This loss explicitly encourages the predicted segmentation boundary to
    align with the image gradient direction, not just magnitude.
    
    Measures cosine similarity between:
    - Gradient of predicted probability map
    - Gradient of input image intensity
    
    Args:
        lambda_align: Weight for alignment term
        boundary_only: If True, only compute near GT boundaries
    """
    def __init__(
        self,
        lambda_align: float = 1.0,
        boundary_only: bool = True,
    ):
        super().__init__()
        self.lambda_align = lambda_align
        self.boundary_only = boundary_only
        
        # Sobel kernels
        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0,  0,  0],
            [1,  2,  1]
        ], dtype=torch.float32).view(1, 1, 3, 3)
        
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)
    
    def _compute_gradients(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute x and y gradients."""
        if x.dim() == 3:
            x = x.unsqueeze(1)
        if x.shape[1] == 3:
            x = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        
        grad_x = F.conv2d(x, self.sobel_x, padding=1)
        grad_y = F.conv2d(x, self.sobel_y, padding=1)
        
        return grad_x.squeeze(1), grad_y.squeeze(1)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute gradient alignment loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
            image: (B, C, H, W) original input image
        """
        if image is None:
            raise ValueError("GradientAlignmentLoss requires the input image.")
        
        # Get prediction probabilities
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        
        # Compute gradients of prediction and image
        pred_grad_x, pred_grad_y = self._compute_gradients(pred_probs)
        img_grad_x, img_grad_y = self._compute_gradients(image)
        
        # Compute gradient magnitudes
        pred_mag = torch.sqrt(pred_grad_x ** 2 + pred_grad_y ** 2 + 1e-8)
        img_mag = torch.sqrt(img_grad_x ** 2 + img_grad_y ** 2 + 1e-8)
        
        # Cosine similarity between gradient directions
        dot_product = pred_grad_x * img_grad_x + pred_grad_y * img_grad_y
        cosine_sim = dot_product / (pred_mag * img_mag + 1e-8)
        
        # We want gradients to be aligned (cosine = 1) or anti-aligned (cosine = -1)
        # Both indicate boundary alignment, so use |cosine|
        alignment = torch.abs(cosine_sim)
        
        # Only consider regions with significant image gradient
        gradient_mask = (img_mag > img_mag.mean()).float()
        
        if self.boundary_only:
            # Compute boundary region
            target_float = target.float().unsqueeze(1)
            padded = F.pad(target_float, (2, 2, 2, 2), mode='replicate')
            dilated = F.max_pool2d(padded, kernel_size=5, stride=1)
            eroded = -F.max_pool2d(-padded, kernel_size=5, stride=1)
            boundary = (dilated - eroded).squeeze(1)
            gradient_mask = gradient_mask * boundary
        
        # Loss: penalize misalignment (1 - |cosine|)
        misalignment = (1.0 - alignment) * gradient_mask
        
        # Normalize by number of edge pixels
        num_edge_pixels = gradient_mask.sum() + 1e-8
        
        return self.lambda_align * misalignment.sum() / num_edge_pixels


# =============================================================================
# Size and Aspect Ratio Constraint Loss
# =============================================================================

class SizeAspectRatioLoss(nn.Module):
    """
    Size and Aspect Ratio Constraint Loss.
    
    Regularizes predicted masks using size and shape statistics from training
    data, penalizing lesions that are implausibly large/small or have 
    unrealistic aspect ratios.
    
    Uses Gaussian priors based on training statistics:
    - Size prior: penalizes deviation from expected lesion size
    - Aspect ratio prior: penalizes deviation from expected shape
    
    The loss allows learned or preset statistics:
    - If stats provided: use directly
    - If not: compute from target masks during training
    
    Args:
        size_mean: Expected lesion size as fraction of image (default 0.15)
        size_std: Standard deviation of size prior (default 0.10)
        aspect_mean: Expected aspect ratio (width/height, default 1.0)
        aspect_std: Standard deviation of aspect ratio (default 0.3)
        lambda_size: Weight for size constraint
        lambda_aspect: Weight for aspect ratio constraint
        min_size: Minimum allowed size (fraction of image)
        max_size: Maximum allowed size (fraction of image)
        use_log_aspect: Use log-space for aspect ratio (more symmetric)
    """
    def __init__(
        self,
        size_mean: float = 0.15,
        size_std: float = 0.10,
        aspect_mean: float = 1.0,
        aspect_std: float = 0.3,
        lambda_size: float = 1.0,
        lambda_aspect: float = 1.0,
        min_size: float = 0.01,
        max_size: float = 0.80,
        use_log_aspect: bool = True,
    ):
        super().__init__()
        self.size_mean = size_mean
        self.size_std = size_std
        self.aspect_mean = aspect_mean
        self.aspect_std = aspect_std
        self.lambda_size = lambda_size
        self.lambda_aspect = lambda_aspect
        self.min_size = min_size
        self.max_size = max_size
        self.use_log_aspect = use_log_aspect
        
        # If using log aspect ratio, convert mean
        if use_log_aspect:
            self.log_aspect_mean = torch.log(torch.tensor(aspect_mean))
    
    def _compute_mask_properties(
        self,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute size and aspect ratio of predicted masks.
        
        Args:
            mask: (B, H, W) probability or binary mask
        
        Returns:
            sizes: (B,) size as fraction of image
            aspect_ratios: (B,) width/height of bounding box
        """
        B, H, W = mask.shape
        total_pixels = H * W
        
        sizes = []
        aspect_ratios = []
        
        for b in range(B):
            # Threshold to binary
            binary = (mask[b] > 0.5).float()
            
            # Size: fraction of image
            size = binary.sum() / total_pixels
            sizes.append(size)
            
            # Aspect ratio from bounding box
            nonzero = torch.nonzero(binary, as_tuple=True)
            if len(nonzero[0]) > 0:
                h_min, h_max = nonzero[0].min(), nonzero[0].max()
                w_min, w_max = nonzero[1].min(), nonzero[1].max()
                height = (h_max - h_min + 1).float()
                width = (w_max - w_min + 1).float()
                aspect = width / (height + 1e-8)
            else:
                aspect = torch.tensor(1.0, device=mask.device)
            
            aspect_ratios.append(aspect)
        
        return torch.stack(sizes), torch.stack(aspect_ratios)
    
    def _gaussian_penalty(
        self,
        x: torch.Tensor,
        mean: float,
        std: float,
    ) -> torch.Tensor:
        """Compute Gaussian negative log-likelihood penalty."""
        return ((x - mean) ** 2) / (2 * std ** 2)
    
    def _hard_size_penalty(
        self,
        size: torch.Tensor,
    ) -> torch.Tensor:
        """Hard penalty for sizes outside allowed range."""
        penalty = torch.zeros_like(size)
        
        # Penalize too small
        too_small = size < self.min_size
        penalty = penalty + too_small.float() * ((self.min_size - size) ** 2) * 100
        
        # Penalize too large
        too_large = size > self.max_size
        penalty = penalty + too_large.float() * ((size - self.max_size) ** 2) * 100
        
        return penalty
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute size and aspect ratio constraint loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks (used for reference)
        
        Returns:
            Loss value
        """
        # Get prediction probabilities
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        
        # Compute mask properties
        pred_sizes, pred_aspects = self._compute_mask_properties(pred_probs)
        
        # Size penalty (Gaussian + hard bounds)
        size_loss = self._gaussian_penalty(pred_sizes, self.size_mean, self.size_std)
        size_loss = size_loss + self._hard_size_penalty(pred_sizes)
        
        # Aspect ratio penalty
        if self.use_log_aspect:
            log_aspects = torch.log(pred_aspects + 1e-8)
            aspect_loss = self._gaussian_penalty(
                log_aspects,
                self.log_aspect_mean.item(),
                self.aspect_std
            )
        else:
            aspect_loss = self._gaussian_penalty(
                pred_aspects,
                self.aspect_mean,
                self.aspect_std
            )
        
        total_loss = self.lambda_size * size_loss.mean() + \
                     self.lambda_aspect * aspect_loss.mean()
        
        return total_loss


class AdaptiveSizeAspectRatioLoss(nn.Module):
    """
    Adaptive Size/Aspect Ratio Loss that learns statistics from data.
    
    Maintains running estimates of size and aspect ratio distributions
    from the training data, using them as soft constraints.
    
    Args:
        momentum: Momentum for running statistics (default 0.1)
        lambda_size: Weight for size constraint
        lambda_aspect: Weight for aspect ratio constraint
        warmup_batches: Number of batches before applying loss
    """
    def __init__(
        self,
        momentum: float = 0.1,
        lambda_size: float = 0.5,
        lambda_aspect: float = 0.5,
        warmup_batches: int = 100,
    ):
        super().__init__()
        self.momentum = momentum
        self.lambda_size = lambda_size
        self.lambda_aspect = lambda_aspect
        self.warmup_batches = warmup_batches
        
        # Running statistics (will be updated during training)
        self.register_buffer('running_size_mean', torch.tensor(0.15))
        self.register_buffer('running_size_std', torch.tensor(0.10))
        self.register_buffer('running_aspect_mean', torch.tensor(0.0))  # log space
        self.register_buffer('running_aspect_std', torch.tensor(0.3))
        self.register_buffer('batch_count', torch.tensor(0))
    
    def _update_statistics(self, target: torch.Tensor):
        """Update running statistics from target masks."""
        B, H, W = target.shape
        total_pixels = H * W
        
        sizes = []
        log_aspects = []
        
        for b in range(B):
            binary = (target[b] > 0.5).float()
            
            # Size
            size = binary.sum() / total_pixels
            if size > 0:
                sizes.append(size)
            
            # Aspect ratio
            nonzero = torch.nonzero(binary, as_tuple=True)
            if len(nonzero[0]) > 0:
                h_min, h_max = nonzero[0].min(), nonzero[0].max()
                w_min, w_max = nonzero[1].min(), nonzero[1].max()
                height = (h_max - h_min + 1).float()
                width = (w_max - w_min + 1).float()
                aspect = width / (height + 1e-8)
                log_aspects.append(torch.log(aspect + 1e-8))
        
        if len(sizes) > 0:
            batch_size_mean = torch.stack(sizes).mean()
            batch_size_std = torch.stack(sizes).std() + 1e-8
            
            self.running_size_mean = (1 - self.momentum) * self.running_size_mean + \
                                     self.momentum * batch_size_mean
            self.running_size_std = (1 - self.momentum) * self.running_size_std + \
                                    self.momentum * batch_size_std
        
        if len(log_aspects) > 0:
            batch_aspect_mean = torch.stack(log_aspects).mean()
            batch_aspect_std = torch.stack(log_aspects).std() + 1e-8
            
            self.running_aspect_mean = (1 - self.momentum) * self.running_aspect_mean + \
                                       self.momentum * batch_aspect_mean
            self.running_aspect_std = (1 - self.momentum) * self.running_aspect_std + \
                                      self.momentum * batch_aspect_std
        
        self.batch_count += 1
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute adaptive size and aspect ratio loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
        """
        # Update statistics during training
        if self.training:
            self._update_statistics(target)
        
        # Skip loss during warmup
        if self.batch_count < self.warmup_batches:
            return torch.tensor(0.0, device=pred.device)
        
        # Get prediction probabilities
        pred_probs = F.softmax(pred, dim=1)[:, 1]
        B, H, W = pred_probs.shape
        total_pixels = H * W
        
        size_losses = []
        aspect_losses = []
        
        for b in range(B):
            binary = (pred_probs[b] > 0.5).float()
            
            # Size loss
            size = binary.sum() / total_pixels
            size_loss = ((size - self.running_size_mean) ** 2) / \
                       (2 * self.running_size_std ** 2 + 1e-8)
            size_losses.append(size_loss)
            
            # Aspect ratio loss
            nonzero = torch.nonzero(binary, as_tuple=True)
            if len(nonzero[0]) > 0:
                h_min, h_max = nonzero[0].min(), nonzero[0].max()
                w_min, w_max = nonzero[1].min(), nonzero[1].max()
                height = (h_max - h_min + 1).float()
                width = (w_max - w_min + 1).float()
                log_aspect = torch.log(width / (height + 1e-8) + 1e-8)
                
                aspect_loss = ((log_aspect - self.running_aspect_mean) ** 2) / \
                             (2 * self.running_aspect_std ** 2 + 1e-8)
            else:
                aspect_loss = torch.tensor(0.0, device=pred.device)
            
            aspect_losses.append(aspect_loss)
        
        total_loss = self.lambda_size * torch.stack(size_losses).mean() + \
                     self.lambda_aspect * torch.stack(aspect_losses).mean()
        
        return total_loss


# =============================================================================
# Intensity Contrast Constraint Loss
# =============================================================================

class IntensityContrastLoss(nn.Module):
    """
    Intensity Contrast Constraint Loss.
    
    Discourages masks where the mean intensity inside vs. outside the lesion
    is too similar. Skin lesions typically have different intensity/color
    from surrounding healthy skin.
    
    The loss penalizes predictions where the contrast between lesion interior
    and surrounding skin is below a threshold, encouraging the model to
    segment regions that are genuinely different.
    
    Loss = max(0, margin - |μ_inside - μ_outside|)
    
    Args:
        margin: Minimum required contrast (normalized, default 0.1)
        lambda_contrast: Weight for contrast loss
        use_all_channels: Whether to average across color channels
        contrast_type: 'absolute' (difference) or 'relative' (ratio)
    """
    def __init__(
        self,
        margin: float = 0.1,
        lambda_contrast: float = 1.0,
        use_all_channels: bool = True,
        contrast_type: str = 'absolute',
    ):
        super().__init__()
        self.margin = margin
        self.lambda_contrast = lambda_contrast
        self.use_all_channels = use_all_channels
        self.contrast_type = contrast_type
    
    def _compute_region_means(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute mean intensity inside and outside mask.
        
        Args:
            image: (B, C, H, W) input image
            mask: (B, H, W) probability mask
        
        Returns:
            inside_mean: (B,) or (B, C) mean intensity inside mask
            outside_mean: (B,) or (B, C) mean intensity outside mask
        """
        B, C, H, W = image.shape
        
        # Expand mask to match image channels
        mask_expanded = mask.unsqueeze(1)  # (B, 1, H, W)
        
        # Soft weighting using probability mask
        # Inside region
        inside_sum = (image * mask_expanded).sum(dim=(2, 3))  # (B, C)
        inside_count = mask.sum(dim=(1, 2)).unsqueeze(1) + 1e-8  # (B, 1)
        inside_mean = inside_sum / inside_count  # (B, C)
        
        # Outside region
        outside_mask = 1.0 - mask_expanded  # (B, 1, H, W)
        outside_sum = (image * outside_mask).sum(dim=(2, 3))  # (B, C)
        outside_count = (1.0 - mask).sum(dim=(1, 2)).unsqueeze(1) + 1e-8  # (B, 1)
        outside_mean = outside_sum / outside_count  # (B, C)
        
        if self.use_all_channels:
            # Average across channels
            inside_mean = inside_mean.mean(dim=1)  # (B,)
            outside_mean = outside_mean.mean(dim=1)  # (B,)
        
        return inside_mean, outside_mean
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute intensity contrast loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
            image: (B, C, H, W) original input image (required)
        
        Returns:
            Loss value
        """
        if image is None:
            raise ValueError("IntensityContrastLoss requires the input image.")
        
        # Get prediction probabilities
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        
        # Compute region means
        inside_mean, outside_mean = self._compute_region_means(image, pred_probs)
        
        # Compute contrast
        if self.contrast_type == 'absolute':
            contrast = torch.abs(inside_mean - outside_mean)
        else:  # relative
            contrast = torch.abs(inside_mean - outside_mean) / \
                      (torch.max(inside_mean, outside_mean) + 1e-8)
        
        # Margin loss: penalize if contrast is below margin
        loss = F.relu(self.margin - contrast)
        
        return self.lambda_contrast * loss.mean()


class MultiScaleContrastLoss(nn.Module):
    """
    Multi-Scale Intensity Contrast Loss.
    
    Computes contrast at multiple scales by considering local neighborhoods
    around the lesion boundary, not just global inside/outside.
    
    This helps ensure that the lesion boundary is placed at locations
    of maximum local contrast.
    
    Args:
        scales: List of neighborhood sizes (in pixels)
        margin: Minimum required contrast
        lambda_contrast: Weight for contrast loss
    """
    def __init__(
        self,
        scales: Tuple[int, ...] = (5, 11, 21),
        margin: float = 0.1,
        lambda_contrast: float = 1.0,
    ):
        super().__init__()
        self.scales = scales
        self.margin = margin
        self.lambda_contrast = lambda_contrast
    
    def _compute_boundary_contrast(
        self,
        image: torch.Tensor,
        mask: torch.Tensor,
        neighborhood_size: int,
    ) -> torch.Tensor:
        """
        Compute contrast in local neighborhoods around boundary.
        
        Args:
            image: (B, C, H, W) input image (grayscale or will be converted)
            mask: (B, H, W) binary or probability mask
            neighborhood_size: Size of local neighborhood
        
        Returns:
            contrast: (B,) local boundary contrast
        """
        if image.shape[1] == 3:
            gray = 0.299 * image[:, 0:1] + 0.587 * image[:, 1:2] + 0.114 * image[:, 2:3]
        else:
            gray = image[:, 0:1]
        
        # Detect boundary
        mask_float = mask.float().unsqueeze(1)
        pad = neighborhood_size // 2
        padded = F.pad(mask_float, (pad, pad, pad, pad), mode='replicate')
        dilated = F.max_pool2d(padded, kernel_size=neighborhood_size, stride=1)
        eroded = -F.max_pool2d(-padded, kernel_size=neighborhood_size, stride=1)
        boundary = (dilated - eroded)  # (B, 1, H, W)
        
        # Inner and outer regions near boundary
        inner_ring = mask_float * boundary
        outer_ring = (1 - mask_float) * boundary
        
        # Mean intensities in each ring
        inner_sum = (gray * inner_ring).sum(dim=(2, 3))
        inner_count = inner_ring.sum(dim=(2, 3)) + 1e-8
        inner_mean = inner_sum / inner_count
        
        outer_sum = (gray * outer_ring).sum(dim=(2, 3))
        outer_count = outer_ring.sum(dim=(2, 3)) + 1e-8
        outer_mean = outer_sum / outer_count
        
        contrast = torch.abs(inner_mean - outer_mean).squeeze(1)
        
        return contrast
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute multi-scale contrast loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
            image: (B, C, H, W) original input image
        """
        if image is None:
            raise ValueError("MultiScaleContrastLoss requires the input image.")
        
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        
        # Compute contrast at each scale
        total_loss = 0.0
        for scale in self.scales:
            contrast = self._compute_boundary_contrast(image, pred_probs, scale)
            scale_loss = F.relu(self.margin - contrast)
            total_loss = total_loss + scale_loss.mean()
        
        return self.lambda_contrast * total_loss / len(self.scales)


class ColorContrastLoss(nn.Module):
    """
    Color Contrast Loss in LAB color space.
    
    Skin lesions often differ from healthy skin in color, not just intensity.
    This loss operates in LAB color space where perceptual color differences
    are more meaningful.
    
    Args:
        margin_l: Minimum contrast in L (lightness) channel
        margin_ab: Minimum contrast in a,b (color) channels
        lambda_l: Weight for lightness contrast
        lambda_ab: Weight for color contrast
    """
    def __init__(
        self,
        margin_l: float = 0.1,
        margin_ab: float = 0.05,
        lambda_l: float = 1.0,
        lambda_ab: float = 0.5,
    ):
        super().__init__()
        self.margin_l = margin_l
        self.margin_ab = margin_ab
        self.lambda_l = lambda_l
        self.lambda_ab = lambda_ab
    
    def _rgb_to_lab_approx(self, rgb: torch.Tensor) -> torch.Tensor:
        """
        Approximate RGB to LAB conversion.
        
        This is a simplified approximation suitable for relative comparisons.
        For exact conversion, use skimage or opencv.
        
        Args:
            rgb: (B, 3, H, W) RGB image in [0, 1]
        
        Returns:
            lab: (B, 3, H, W) approximate LAB representation
        """
        # Simple approximation: L from luminance, a/b from color differences
        L = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        a = rgb[:, 0:1] - rgb[:, 1:2]  # R - G (rough approximation)
        b = rgb[:, 1:2] - rgb[:, 2:3]  # G - B (rough approximation)
        
        return torch.cat([L, a, b], dim=1)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute color contrast loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
            image: (B, 3, H, W) RGB input image
        """
        if image is None:
            raise ValueError("ColorContrastLoss requires the input image.")
        
        if image.shape[1] != 3:
            raise ValueError("ColorContrastLoss requires RGB image (3 channels).")
        
        pred_probs = F.softmax(pred, dim=1)[:, 1]  # (B, H, W)
        
        # Convert to LAB-like space
        lab = self._rgb_to_lab_approx(image)
        
        # Compute means inside and outside
        mask = pred_probs.unsqueeze(1)  # (B, 1, H, W)
        
        inside_sum = (lab * mask).sum(dim=(2, 3))
        inside_count = mask.sum(dim=(2, 3)) + 1e-8
        inside_mean = inside_sum / inside_count  # (B, 3)
        
        outside_mask = 1.0 - mask
        outside_sum = (lab * outside_mask).sum(dim=(2, 3))
        outside_count = outside_mask.sum(dim=(2, 3)) + 1e-8
        outside_mean = outside_sum / outside_count  # (B, 3)
        
        # Contrast for each channel
        contrast = torch.abs(inside_mean - outside_mean)  # (B, 3)
        
        # Margin losses
        l_loss = F.relu(self.margin_l - contrast[:, 0])
        ab_loss = F.relu(self.margin_ab - contrast[:, 1:].mean(dim=1))
        
        total_loss = self.lambda_l * l_loss.mean() + self.lambda_ab * ab_loss.mean()
        
        return total_loss


# =============================================================================
# Combined Biophysical Prior Loss
# =============================================================================

class BiophysicalPriorLoss(nn.Module):
    """
    Combined Biophysical Prior Loss for skin lesion segmentation.
    
    Combines all biophysical priors into a single module:
    1. Edge-aware gradient alignment
    2. Size and aspect ratio constraints
    3. Intensity/color contrast constraints
    
    This provides a convenient wrapper for adding domain-specific priors
    to any base segmentation loss.
    
    Usage:
        base_loss = CombinedLoss([
            (CrossEntropyLoss(), 1.0),
            (DiceLoss(), 0.5),
        ])
        
        biophysical_loss = BiophysicalPriorLoss(
            base_loss=base_loss,
            use_edge_aware=True,
            use_size_aspect=True,
            use_contrast=True,
        )
        
        # In training loop:
        loss = biophysical_loss(pred, target, image=x)
    
    Args:
        base_loss: Base segmentation loss (e.g., CE + Dice)
        use_edge_aware: Whether to use edge-aware gradient loss
        use_size_aspect: Whether to use size/aspect ratio constraints
        use_contrast: Whether to use intensity contrast loss
        lambda_edge: Weight for edge-aware loss
        lambda_size: Weight for size/aspect loss
        lambda_contrast: Weight for contrast loss
        **kwargs: Additional arguments for individual losses
    """
    def __init__(
        self,
        base_loss: nn.Module,
        use_edge_aware: bool = True,
        use_size_aspect: bool = True,
        use_contrast: bool = True,
        lambda_edge: float = 0.5,
        lambda_size: float = 0.1,
        lambda_contrast: float = 0.3,
        # Edge-aware params
        edge_lambda_grad: float = 2.0,
        # Size/aspect params
        size_mean: float = 0.15,
        size_std: float = 0.10,
        aspect_mean: float = 1.0,
        aspect_std: float = 0.3,
        # Contrast params
        contrast_margin: float = 0.1,
    ):
        super().__init__()
        self.base_loss = base_loss
        self.lambda_edge = lambda_edge
        self.lambda_size = lambda_size
        self.lambda_contrast = lambda_contrast
        
        # Initialize component losses
        self.edge_loss = None
        self.size_aspect_loss = None
        self.contrast_loss = None
        
        if use_edge_aware:
            self.edge_loss = EdgeAwareGradientLoss(lambda_grad=edge_lambda_grad)
        
        if use_size_aspect:
            self.size_aspect_loss = SizeAspectRatioLoss(
                size_mean=size_mean,
                size_std=size_std,
                aspect_mean=aspect_mean,
                aspect_std=aspect_std,
            )
        
        if use_contrast:
            self.contrast_loss = IntensityContrastLoss(margin=contrast_margin)
    
    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        image: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> torch.Tensor:
        """
        Compute combined biophysical prior loss.
        
        Args:
            pred: (B, C, H, W) predicted logits
            target: (B, H, W) ground truth masks
            image: (B, C, H, W) original input image (required for some losses)
            return_components: If True, return dict with individual losses
        """
        components = {}
        
        # Base loss - check if it supports return_components
        base_val = None
        if return_components:
            # Try to call with return_components, fall back if not supported
            try:
                result = self.base_loss(pred, target, return_components=True)
                if isinstance(result, tuple):
                    base_val, base_components = result
                    components.update(base_components)
                else:
                    base_val = result
            except TypeError:
                # Base loss doesn't support return_components
                base_val = self.base_loss(pred, target)
        
        if base_val is None:
            base_val = self.base_loss(pred, target)
        
        components['base_loss'] = base_val.item()
        
        total_loss = base_val
        
        # Edge-aware loss
        if self.edge_loss is not None:
            if image is None:
                raise ValueError("BiophysicalPriorLoss with edge_aware requires image input.")
            edge_val = self.edge_loss(pred, target, image=image)
            total_loss = total_loss + self.lambda_edge * edge_val
            components['edge_aware_loss'] = edge_val.item()
        
        # Size/aspect ratio loss
        if self.size_aspect_loss is not None:
            size_val = self.size_aspect_loss(pred, target)
            total_loss = total_loss + self.lambda_size * size_val
            components['size_aspect_loss'] = size_val.item()
        
        # Contrast loss
        if self.contrast_loss is not None:
            if image is None:
                raise ValueError("BiophysicalPriorLoss with contrast requires image input.")
            contrast_val = self.contrast_loss(pred, target, image=image)
            total_loss = total_loss + self.lambda_contrast * contrast_val
            components['contrast_loss'] = contrast_val.item()
        
        if return_components:
            return total_loss, components
        return total_loss


# =============================================================================
# Example usage and testing
# =============================================================================

if __name__ == "__main__":
    print("Testing additional loss functions...")
    print("=" * 60)
    
    # Create dummy data
    batch_size = 4
    num_classes = 2
    H, W = 256, 256
    
    # Predictions and targets
    pred = torch.randn(batch_size, num_classes, H, W)
    target = torch.zeros(batch_size, H, W, dtype=torch.long)
    
    # Create circular lesion targets
    for b in range(batch_size):
        cy, cx = H // 2 + torch.randint(-30, 30, (1,)).item(), W // 2 + torch.randint(-30, 30, (1,)).item()
        ry, rx = 40 + torch.randint(-10, 10, (1,)).item(), 50 + torch.randint(-10, 10, (1,)).item()
        y_coords = torch.arange(H).unsqueeze(1).expand(H, W)
        x_coords = torch.arange(W).unsqueeze(0).expand(H, W)
        ellipse = ((y_coords - cy) / ry) ** 2 + ((x_coords - cx) / rx) ** 2 < 1
        target[b] = ellipse.long()
    
    # Fake RGB image
    image = torch.rand(batch_size, 3, H, W)
    # Make lesion region darker
    for b in range(batch_size):
        image[b, :, target[b] == 1] *= 0.5
    
    print("\n1. Testing EdgeAwareGradientLoss...")
    edge_loss = EdgeAwareGradientLoss(lambda_grad=2.0)
    loss_val = edge_loss(pred, target, image=image)
    print(f"   Loss: {loss_val.item():.4f}")
    
    print("\n2. Testing GradientAlignmentLoss...")
    align_loss = GradientAlignmentLoss(lambda_align=1.0)
    loss_val = align_loss(pred, target, image=image)
    print(f"   Loss: {loss_val.item():.4f}")
    
    print("\n3. Testing SizeAspectRatioLoss...")
    size_loss = SizeAspectRatioLoss(size_mean=0.15, aspect_mean=1.0)
    loss_val = size_loss(pred, target)
    print(f"   Loss: {loss_val.item():.4f}")
    
    print("\n4. Testing AdaptiveSizeAspectRatioLoss...")
    adaptive_loss = AdaptiveSizeAspectRatioLoss(warmup_batches=0)
    adaptive_loss.train()
    loss_val = adaptive_loss(pred, target)
    print(f"   Loss: {loss_val.item():.4f}")
    print(f"   Running size mean: {adaptive_loss.running_size_mean.item():.4f}")
    print(f"   Running aspect mean (log): {adaptive_loss.running_aspect_mean.item():.4f}")
    
    print("\n5. Testing IntensityContrastLoss...")
    contrast_loss = IntensityContrastLoss(margin=0.1)
    loss_val = contrast_loss(pred, target, image=image)
    print(f"   Loss: {loss_val.item():.4f}")
    
    print("\n6. Testing MultiScaleContrastLoss...")
    ms_contrast = MultiScaleContrastLoss(scales=(5, 11, 21))
    loss_val = ms_contrast(pred, target, image=image)
    print(f"   Loss: {loss_val.item():.4f}")
    
    print("\n7. Testing ColorContrastLoss...")
    color_loss = ColorContrastLoss()
    loss_val = color_loss(pred, target, image=image)
    print(f"   Loss: {loss_val.item():.4f}")
    
    print("\n8. Testing BiophysicalPriorLoss (combined)...")
    from torch.nn import CrossEntropyLoss as CE
    
    # Simple base loss for testing
    class SimpleCE(nn.Module):
        def forward(self, pred, target):
            return F.cross_entropy(pred, target)
    
    bio_loss = BiophysicalPriorLoss(
        base_loss=SimpleCE(),
        use_edge_aware=True,
        use_size_aspect=True,
        use_contrast=True,
        lambda_edge=0.5,
        lambda_size=0.1,
        lambda_contrast=0.3,
    )
    
    loss_val, components = bio_loss(pred, target, image=image, return_components=True)
    print(f"   Total loss: {loss_val.item():.4f}")
    print(f"   Components: {components}")
    
    print("\n" + "=" * 60)
    print("All tests passed!")