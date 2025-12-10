"""
DeepLabV3+ Model Factory with Pretrained Backbone Support.

Provides helper functions to create DeepLabV3+ models with various backbones
(ResNet50, ResNet101, MobileNetV3) using ImageNet-pretrained weights.
"""

from typing import Optional, Dict, Any, Literal
import torch
import torch.nn as nn
from torchvision.models.segmentation import (
    deeplabv3_resnet50,
    deeplabv3_resnet101,
    deeplabv3_mobilenet_v3_large,
    DeepLabV3_ResNet50_Weights,
    DeepLabV3_ResNet101_Weights,
    DeepLabV3_MobileNet_V3_Large_Weights,
)


BackboneType = Literal["resnet50", "resnet101", "mobilenet_v3_large"]


def create_deeplabv3plus(
    backbone: BackboneType = "resnet101",
    num_classes: int = 2,
    pretrained_backbone: bool = True,
    pretrained_segmentation: bool = False,
) -> nn.Module:
    """
    Create a DeepLabV3+ model with the specified backbone.
    
    Args:
        backbone: Backbone architecture. One of:
            - "resnet50": ResNet-50 backbone (~62.7G FLOPs)
            - "resnet101": ResNet-101 backbone (deeper, more accurate)
            - "mobilenet_v3_large": MobileNetV3-Large (~17.0G FLOPs, lightweight)
        num_classes: Number of output segmentation classes (default 2 for binary)
        pretrained_backbone: If True, use ImageNet-pretrained backbone weights
        pretrained_segmentation: If True, use COCO/VOC-pretrained full model weights
            (will override num_classes to 21, then replace classifier)
    
    Returns:
        DeepLabV3+ model ready for training/inference
    
    Example:
        >>> model = create_deeplabv3plus("resnet101", num_classes=2, pretrained_backbone=True)
        >>> x = torch.randn(1, 3, 256, 256)
        >>> out = model(x)['out']  # (1, 2, 256, 256)
    """
    # Select the appropriate model constructor and weights
    model_configs = {
        "resnet50": {
            "constructor": deeplabv3_resnet50,
            "weights": DeepLabV3_ResNet50_Weights.DEFAULT,
        },
        "resnet101": {
            "constructor": deeplabv3_resnet101,
            "weights": DeepLabV3_ResNet101_Weights.DEFAULT,
        },
        "mobilenet_v3_large": {
            "constructor": deeplabv3_mobilenet_v3_large,
            "weights": DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT,
        },
    }
    
    if backbone not in model_configs:
        raise ValueError(
            f"Unknown backbone: {backbone}. "
            f"Choose from: {list(model_configs.keys())}"
        )
    
    config = model_configs[backbone]
    constructor = config["constructor"]
    
    if pretrained_segmentation:
        # Load full pretrained segmentation model (COCO/VOC weights)
        # This includes both backbone AND decoder pretrained weights
        model = constructor(weights=config["weights"])
        
        # Replace classifier head for custom number of classes
        if num_classes != 21:  # COCO/VOC has 21 classes
            _replace_classifier(model, num_classes)
    else:
        # Load with pretrained backbone only (ImageNet weights)
        # The segmentation head will be randomly initialized
        model = constructor(
            weights_backbone="IMAGENET1K_V1" if pretrained_backbone else None,
            num_classes=num_classes,
        )
    
    return model


def _replace_classifier(model: nn.Module, num_classes: int) -> None:
    """Replace the classifier head to match the desired number of classes."""
    # DeepLabV3 has classifier in model.classifier[-1]
    in_channels = model.classifier[-1].in_channels
    model.classifier[-1] = nn.Conv2d(in_channels, num_classes, kernel_size=1)
    
    # Also replace auxiliary classifier if present
    if model.aux_classifier is not None:
        in_channels_aux = model.aux_classifier[-1].in_channels
        model.aux_classifier[-1] = nn.Conv2d(in_channels_aux, num_classes, kernel_size=1)


def create_deeplabv3_resnet50(
    num_classes: int = 2,
    pretrained_backbone: bool = True,
) -> nn.Module:
    """Create DeepLabV3+ with ResNet-50 backbone."""
    return create_deeplabv3plus(
        backbone="resnet50",
        num_classes=num_classes,
        pretrained_backbone=pretrained_backbone,
    )


def create_deeplabv3_resnet101(
    num_classes: int = 2,
    pretrained_backbone: bool = True,
) -> nn.Module:
    """Create DeepLabV3+ with ResNet-101 backbone."""
    return create_deeplabv3plus(
        backbone="resnet101",
        num_classes=num_classes,
        pretrained_backbone=pretrained_backbone,
    )


def create_deeplabv3_mobilenet(
    num_classes: int = 2,
    pretrained_backbone: bool = True,
) -> nn.Module:
    """Create DeepLabV3+ with MobileNetV3-Large backbone (lightweight)."""
    return create_deeplabv3plus(
        backbone="mobilenet_v3_large",
        num_classes=num_classes,
        pretrained_backbone=pretrained_backbone,
    )


# =============================================================================
# Verification utilities
# =============================================================================

def verify_pretrained_weights(
    model: nn.Module,
    backbone: BackboneType = "resnet101",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Verify that a model has pretrained (non-random) weights.
    
    This compares the backbone weights against a randomly initialized model
    and checks weight statistics to confirm pretrained weights are loaded.
    
    Args:
        model: The model to verify
        backbone: The backbone type used (for comparison)
        verbose: Whether to print detailed information
    
    Returns:
        Dictionary with verification results:
            - is_pretrained: bool, True if weights appear to be pretrained
            - weight_stats: dict with mean, std, min, max of backbone weights
            - random_comparison: bool, True if weights differ from random init
    """
    results = {
        "is_pretrained": False,
        "weight_stats": {},
        "random_comparison": False,
        "checks_passed": [],
        "checks_failed": [],
    }
    
    # Get backbone parameters
    backbone_params = []
    for name, param in model.named_parameters():
        if "backbone" in name and "weight" in name:
            backbone_params.append((name, param.data.clone()))
    
    if not backbone_params:
        if verbose:
            print("Warning: No backbone parameters found")
        return results
    
    # Compute weight statistics
    all_weights = torch.cat([p.flatten() for _, p in backbone_params])
    stats = {
        "mean": all_weights.mean().item(),
        "std": all_weights.std().item(),
        "min": all_weights.min().item(),
        "max": all_weights.max().item(),
        "num_params": all_weights.numel(),
    }
    results["weight_stats"] = stats
    
    if verbose:
        print("=" * 60)
        print("PRETRAINED WEIGHTS VERIFICATION")
        print("=" * 60)
        print(f"\nBackbone weight statistics:")
        print(f"  Mean:       {stats['mean']:.6f}")
        print(f"  Std:        {stats['std']:.6f}")
        print(f"  Min:        {stats['min']:.6f}")
        print(f"  Max:        {stats['max']:.6f}")
        print(f"  Num params: {stats['num_params']:,}")
    
    # Check 1: Weight statistics are in expected range for pretrained models
    # Pretrained ImageNet models typically have small, well-distributed weights
    std_check = 0.01 < stats["std"] < 0.5
    mean_check = abs(stats["mean"]) < 0.1
    
    if std_check:
        results["checks_passed"].append("std_in_range")
    else:
        results["checks_failed"].append("std_in_range")
    
    if mean_check:
        results["checks_passed"].append("mean_near_zero")
    else:
        results["checks_failed"].append("mean_near_zero")
    
    # Check 2: Compare against randomly initialized model
    model_configs = {
        "resnet50": deeplabv3_resnet50,
        "resnet101": deeplabv3_resnet101,
        "mobilenet_v3_large": deeplabv3_mobilenet_v3_large,
    }
    
    if backbone in model_configs:
        # Create a randomly initialized model (no pretrained weights)
        random_model = model_configs[backbone](weights=None, weights_backbone=None, num_classes=2)
        
        # Compare first conv layer weights
        model_first_conv = None
        random_first_conv = None
        
        for name, param in model.named_parameters():
            if "backbone" in name and "conv" in name and "weight" in name:
                model_first_conv = param.data
                break
        
        for name, param in random_model.named_parameters():
            if "backbone" in name and "conv" in name and "weight" in name:
                random_first_conv = param.data
                break
        
        if model_first_conv is not None and random_first_conv is not None:
            # Check if weights are different from random initialization
            weight_diff = (model_first_conv - random_first_conv).abs().mean().item()
            results["random_comparison"] = weight_diff > 0.01
            
            if results["random_comparison"]:
                results["checks_passed"].append("differs_from_random")
            else:
                results["checks_failed"].append("differs_from_random")
            
            if verbose:
                print(f"\nComparison with random initialization:")
                print(f"  Mean absolute difference: {weight_diff:.6f}")
                print(f"  Differs from random: {results['random_comparison']}")
    
    # Check 3: Verify specific known values for pretrained ResNet
    # First conv layer of pretrained ResNet has known characteristics
    known_value_check = False
    for name, param in model.named_parameters():
        if "backbone.conv1.weight" in name or "backbone.features.0.0.weight" in name:
            # Pretrained models have specific value distributions
            layer_std = param.data.std().item()
            # ImageNet pretrained first conv typically has std around 0.1-0.3
            known_value_check = 0.05 < layer_std < 0.5
            break
    
    if known_value_check:
        results["checks_passed"].append("known_value_range")
    else:
        results["checks_failed"].append("known_value_range")
    
    # Final determination
    results["is_pretrained"] = len(results["checks_passed"]) >= 2
    
    if verbose:
        print(f"\nVerification checks:")
        print(f"  ✓ Passed: {results['checks_passed']}")
        if results["checks_failed"]:
            print(f"  ✗ Failed: {results['checks_failed']}")
        print(f"\nConclusion: Weights are {'PRETRAINED' if results['is_pretrained'] else 'NOT PRETRAINED / RANDOM'}")
        print("=" * 60)
    
    return results


def print_model_info(model: nn.Module, backbone: BackboneType = "resnet101") -> None:
    """Print detailed model information including parameter counts."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    backbone_params = sum(
        p.numel() for n, p in model.named_parameters() if "backbone" in n
    )
    classifier_params = sum(
        p.numel() for n, p in model.named_parameters() if "classifier" in n
    )
    
    print("=" * 60)
    print(f"MODEL INFORMATION: DeepLabV3+ ({backbone})")
    print("=" * 60)
    print(f"Total parameters:      {total_params:,}")
    print(f"Trainable parameters:  {trainable_params:,}")
    print(f"Backbone parameters:   {backbone_params:,}")
    print(f"Classifier parameters: {classifier_params:,}")
    print(f"Model size (MB):       {total_params * 4 / 1024 / 1024:.1f}")
    print("=" * 60)


"""
Fine-tuning Utilities for Transfer Learning.

Provides utilities for:
- Freezing/unfreezing layers
- Gradual unfreezing
- Discriminative learning rates (different LR per layer group)
- Layer-wise learning rate decay
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Optional, List, Dict, Tuple, Union
import re


# =============================================================================
# Layer Freezing Utilities
# =============================================================================

def freeze_model(model: nn.Module) -> None:
    """Freeze all parameters in the model."""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_model(model: nn.Module) -> None:
    """Unfreeze all parameters in the model."""
    for param in model.parameters():
        param.requires_grad = True


def freeze_layers(
    model: nn.Module,
    layer_names: Optional[List[str]] = None,
    layer_patterns: Optional[List[str]] = None,
) -> List[str]:
    """
    Freeze specific layers by name or pattern.
    
    Args:
        model: The model
        layer_names: Exact layer names to freeze
        layer_patterns: Regex patterns to match layer names
    
    Returns:
        List of frozen layer names
    
    Example:
        # Freeze all layers containing 'encoder'
        freeze_layers(model, layer_patterns=['.*encoder.*'])
        
        # Freeze specific layers
        freeze_layers(model, layer_names=['backbone.conv1', 'backbone.bn1'])
    """
    frozen = []
    layer_names = layer_names or []
    layer_patterns = [re.compile(p) for p in (layer_patterns or [])]
    
    for name, param in model.named_parameters():
        should_freeze = False
        
        # Check exact names
        if name in layer_names:
            should_freeze = True
        
        # Check patterns
        for pattern in layer_patterns:
            if pattern.match(name):
                should_freeze = True
                break
        
        if should_freeze:
            param.requires_grad = False
            frozen.append(name)
    
    return frozen


def unfreeze_layers(
    model: nn.Module,
    layer_names: Optional[List[str]] = None,
    layer_patterns: Optional[List[str]] = None,
) -> List[str]:
    """
    Unfreeze specific layers by name or pattern.
    
    Args:
        model: The model
        layer_names: Exact layer names to unfreeze
        layer_patterns: Regex patterns to match layer names
    
    Returns:
        List of unfrozen layer names
    """
    unfrozen = []
    layer_names = layer_names or []
    layer_patterns = [re.compile(p) for p in (layer_patterns or [])]
    
    for name, param in model.named_parameters():
        should_unfreeze = False
        
        if name in layer_names:
            should_unfreeze = True
        
        for pattern in layer_patterns:
            if pattern.match(name):
                should_unfreeze = True
                break
        
        if should_unfreeze:
            param.requires_grad = True
            unfrozen.append(name)
    
    return unfrozen

def create_finetuning_optimizer(
    model: nn.Module,
    backbone_lr: float = 1e-5,
    classifier_lr: float = 1e-4,
    weight_decay: float = 0.01,
) -> Optimizer:
    """
    Create optimizer with different learning rates for backbone and classifier.
    
    Args:
        model: DeepLabV3 model
        backbone_lr: Learning rate for backbone (lower for pretrained)
        classifier_lr: Learning rate for classifier (higher for new layers)
        weight_decay: Weight decay
    
    Returns:
        Configured AdamW optimizer
    """
    backbone_params = []
    classifier_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        if 'backbone' in name:
            backbone_params.append(param)
        else:
            classifier_params.append(param)
    
    param_groups = []
    if backbone_params:
        param_groups.append({
            'params': backbone_params,
            'lr': backbone_lr,
            'name': 'backbone',
        })
    if classifier_params:
        param_groups.append({
            'params': classifier_params,
            'lr': classifier_lr,
            'name': 'classifier',
        })
    
    print(f"Optimizer setup:")
    print(f"  Backbone:   {len(backbone_params)} params, lr={backbone_lr:.2e}")
    print(f"  Classifier: {len(classifier_params)} params, lr={classifier_lr:.2e}")
    
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)

def get_pretrained_state_dict(model: nn.Module) -> dict:
    """
    Get a copy of the current model weights for L2-SP regularization.
    Call this BEFORE any training to store the pretrained starting point.
    
    Args:
        model: The pretrained model
    
    Returns:
        Dict of cloned parameter tensors
    """
    return {
        name: param.clone().detach()
        for name, param in model.named_parameters()
    }


def get_trainable_params(model: nn.Module) -> Tuple[int, int, List[str]]:
    """
    Get counts and names of trainable vs frozen parameters.
    
    Returns:
        Tuple of (trainable_count, frozen_count, trainable_names)
    """
    trainable_names = []
    trainable_count = 0
    frozen_count = 0
    
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_count += param.numel()
            trainable_names.append(name)
        else:
            frozen_count += param.numel()
    
    return trainable_count, frozen_count, trainable_names


def print_trainable_status(model: nn.Module) -> None:
    """Print which layers are trainable vs frozen."""
    trainable, frozen, names = get_trainable_params(model)
    total = trainable + frozen
    
    print("=" * 60)
    print("MODEL TRAINABLE STATUS")
    print("=" * 60)
    print(f"Trainable parameters: {trainable:,} ({100*trainable/total:.1f}%)")
    print(f"Frozen parameters:    {frozen:,} ({100*frozen/total:.1f}%)")
    print(f"Total parameters:     {total:,}")
    print("-" * 60)
    print("Trainable layers:")
    for name in names[:20]:  # Show first 20
        print(f"  ✓ {name}")
    if len(names) > 20:
        print(f"  ... and {len(names) - 20} more")
    print("=" * 60)


import torch.nn as nn

def freeze_backbone_train_classifier(model: nn.Module, freeze_backbone_bn_stats: bool = True) -> None:
    for p in model.backbone.parameters():
        p.requires_grad = False

    if freeze_backbone_bn_stats:
        for m in model.backbone.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                m.eval()

    for p in model.classifier.parameters():
        p.requires_grad = True


def freeze_except_last_n_backbone_blocks(model: nn.Module, n: int, freeze_bn_stats: bool = True) -> None:
    assert 0 <= n <= 4, "For ResNet backbones, n should be in [0..4]"

    # 1) freeze EVERYTHING
    for p in model.parameters():
        p.requires_grad = False

    # 2) always unfreeze classifier
    for p in model.classifier.parameters():
        p.requires_grad = True

    # 3) optionally unfreeze last N backbone blocks (from the top)
    blocks = [model.backbone.layer4, model.backbone.layer3, model.backbone.layer2, model.backbone.layer1]
    for block in blocks[:n]:
        for p in block.parameters():
            p.requires_grad = True

    # 4) freeze BN running stats for any frozen backbone parts (simple rule: freeze all backbone BN stats)
    if freeze_bn_stats:
        for m in model.backbone.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                m.eval()

import torch.nn as nn

def freeze_except_last_n_backbone_blocks(model: nn.Module, n: int, freeze_bn_stats: bool = True) -> None:
    assert 0 <= n <= 4, "For ResNet backbones, n should be in [0..4]"

    # 1) freeze EVERYTHING
    for p in model.parameters():
        p.requires_grad = False

    # 2) always unfreeze classifier
    for p in model.classifier.parameters():
        p.requires_grad = True

    # 3) optionally unfreeze last N backbone blocks (from the top)
    blocks = [model.backbone.layer4, model.backbone.layer3, model.backbone.layer2, model.backbone.layer1]
    for block in blocks[:n]:
        for p in block.parameters():
            p.requires_grad = True

    # 4) freeze BN running stats for any frozen backbone parts (simple rule: freeze all backbone BN stats)
    if freeze_bn_stats:
        for m in model.backbone.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                m.eval()

def freeze_all_then_unfreeze_tail(
    model: nn.Module,
    n_classifier_modules: int,
    n_backbone_blocks: int,
    freeze_backbone_bn_stats: bool = True,
) -> None:
    """
    1) freeze everything
    2) unfreeze last n_classifier_modules of model.classifier
    3) unfreeze last n_backbone_blocks of backbone: layer4, layer3, layer2, layer1

    This *can* 'bleed into backbone' because we explicitly do it.
    """
    for p in model.parameters():
        p.requires_grad = False

    # classifier tail
    n_classifier_modules = max(0, min(n_classifier_modules, len(model.classifier)))
    for i in range(len(model.classifier) - n_classifier_modules, len(model.classifier)):
        for p in model.classifier[i].parameters():
            p.requires_grad = True

    # backbone tail blocks (ResNet)
    blocks = [model.backbone.layer4, model.backbone.layer3, model.backbone.layer2, model.backbone.layer1]
    n_backbone_blocks = max(0, min(n_backbone_blocks, len(blocks)))
    for blk in blocks[:n_backbone_blocks]:
        for p in blk.parameters():
            p.requires_grad = True

    # BN stats for any frozen backbone parts (coarse but safe)
    if freeze_backbone_bn_stats:
        for m in model.backbone.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                m.eval()

import torch.nn as nn

def _count_params(module: nn.Module):
    total = 0
    trainable = 0
    for p in module.parameters(recurse=False):
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total

def _count_params_recursive(module: nn.Module):
    total = 0
    trainable = 0
    for p in module.parameters(recurse=True):
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return trainable, total

def pretty_print_freeze(
    model: nn.Module,
    *,
    max_depth: int = 6,
    show_full_paths: bool = False,
    show_only_with_params: bool = True,
    show_local_counts: bool = False,  # local = params owned by module itself (not children)
) -> None:
    """
    Nicely prints the module tree + frozen/trainable status.

    max_depth: how deep to recurse
    show_full_paths: print full module path (helpful in big models)
    show_only_with_params: skip modules that have zero parameters (keeps it clean)
    show_local_counts: also show "local" parameter counts for each module
    """

    def status_icon(trainable: int, total: int) -> str:
        if total == 0:
            return "·"
        if trainable == 0:
            return "✗"
        if trainable == total:
            return "✓"
        return "~"

    def walk(module: nn.Module, name: str, depth: int, prefix: str):
        # recursive counts decide the status
        tr, tot = _count_params_recursive(module)
        if show_only_with_params and tot == 0:
            return

        icon = status_icon(tr, tot)
        cls = module.__class__.__name__

        # optional local counts (params directly in this module)
        if show_local_counts:
            ltr, ltot = _count_params(module)
            extra = f" | local {ltr:,}/{ltot:,}"
        else:
            extra = ""

        label = prefix if show_full_paths else name
        indent = "  " * depth
        print(f"{indent}{icon} {label} ({cls})  {tr:,}/{tot:,} trainable{extra}")

        if depth >= max_depth:
            return

        for child_name, child in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            walk(child, child_name, depth + 1, child_prefix)

    # header
    print("=" * 80)
    print("MODEL FREEZE MAP  (✓ trainable, ✗ frozen, ~ mixed, · no params)")
    print("=" * 80)

    walk(model, "model", 0, "")

    # summary
    tr, tot = _count_params_recursive(model)
    fr = tot - tr
    pct = (100.0 * tr / tot) if tot > 0 else 0.0
    print("-" * 80)
    print(f"Summary:")
    print(f"  Trainable params:   {tr:,}  ({pct:.2f}%)")
    print(f"  Frozen params:      {fr:,}  ({100.0 - pct:.2f}%)")
    print(f"  Total params:       {tot:,}")
    print("=" * 80)
