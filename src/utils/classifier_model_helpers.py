"""
EfficientNetV2 Classifier Factory with Pretrained Backbone Support.

Provides helper functions to create EfficientNetV2 classifiers with 
ImageNet-pretrained weights.
"""

from typing import Literal
import torch
import torch.nn as nn
from torchvision.models import (
    efficientnet_v2_s,
    efficientnet_v2_m,
    efficientnet_v2_l,
    EfficientNet_V2_S_Weights,
    EfficientNet_V2_M_Weights,
    EfficientNet_V2_L_Weights,
)


EfficientNetVariant = Literal["s", "m", "l"]


def create_efficientnet_v2(
    variant: EfficientNetVariant = "s",
    num_classes: int = 1000,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """
    Create an EfficientNetV2 classifier with pretrained ImageNet weights.
    
    Args:
        variant: Model variant. One of:
            - "s": EfficientNetV2-Small (~21M params, faster)
            - "m": EfficientNetV2-Medium (~54M params, balanced)
            - "l": EfficientNetV2-Large (~119M params, highest accuracy)
        num_classes: Number of output classes (default 1000 for ImageNet)
        pretrained: If True, use ImageNet-pretrained weights
        dropout: Dropout rate for classifier head (default 0.2)
    
    Returns:
        EfficientNetV2 model ready for training/inference
    
    Example:
        >>> # Binary classification with pretrained weights
        >>> model = create_efficientnet_v2("s", num_classes=2, pretrained=True)
        >>> x = torch.randn(1, 3, 224, 224)
        >>> out = model(x)  # (1, 2)
    """
    model_configs = {
        "s": {
            "constructor": efficientnet_v2_s,
            "weights": EfficientNet_V2_S_Weights.IMAGENET1K_V1,
        },
        "m": {
            "constructor": efficientnet_v2_m,
            "weights": EfficientNet_V2_M_Weights.IMAGENET1K_V1,
        },
        "l": {
            "constructor": efficientnet_v2_l,
            "weights": EfficientNet_V2_L_Weights.IMAGENET1K_V1,
        },
    }
    
    if variant not in model_configs:
        raise ValueError(
            f"Unknown variant: {variant}. "
            f"Choose from: {list(model_configs.keys())}"
        )
    
    config = model_configs[variant]
    constructor = config["constructor"]
    
    if pretrained:
        # Load pretrained model
        model = constructor(weights=config["weights"])
        
        # Replace classifier head for custom number of classes
        if num_classes != 1000:
            _replace_classifier(model, num_classes, dropout)
    else:
        # Create from scratch with random initialization
        model = constructor(weights=None, num_classes=num_classes, dropout=dropout)
    
    return model


def _replace_classifier(
    model: nn.Module, 
    num_classes: int, 
    dropout: float = 0.2
) -> None:
    """Replace the classifier head to match the desired number of classes."""
    # EfficientNet has classifier in model.classifier
    # Structure: Sequential(Dropout, Linear)
    in_features = model.classifier[-1].in_features
    
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes),
    )


# Convenience functions for each variant
def create_efficientnet_v2_s(
    num_classes: int = 1000,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Create EfficientNetV2-Small (lightweight, ~21M params)."""
    return create_efficientnet_v2(
        variant="s",
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
    )


def create_efficientnet_v2_m(
    num_classes: int = 1000,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Create EfficientNetV2-Medium (balanced, ~54M params)."""
    return create_efficientnet_v2(
        variant="m",
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
    )


def create_efficientnet_v2_l(
    num_classes: int = 1000,
    pretrained: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """Create EfficientNetV2-Large (high accuracy, ~119M params)."""
    return create_efficientnet_v2(
        variant="l",
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
    )

def create_efficientnet_v2_with_mask(
    variant: str = "s",
    num_classes: int = 7,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """
    Create EfficientNetV2 that accepts 4-channel input (RGB + mask).
    
    Modifies first conv layer to accept RGBM input while preserving
    pretrained weights for RGB channels.
    """
    # Create standard model
    model = create_efficientnet_v2(
        variant=variant,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout=dropout,
    )
    
    # Get first conv layer
    first_conv = model.features[0][0]  # features[0][0] is the first Conv2d
    
    # Save pretrained RGB weights
    pretrained_weight = first_conv.weight.data.clone()  # (out_ch, 3, k, k)
    
    # Create new 4-channel conv layer
    new_first_conv = nn.Conv2d(
        in_channels=4,  # RGB + Mask
        out_channels=first_conv.out_channels,
        kernel_size=first_conv.kernel_size,
        stride=first_conv.stride,
        padding=first_conv.padding,
        bias=first_conv.bias is not None,
    )
    
    # Initialize new layer
    with torch.no_grad():
        # Copy RGB weights
        new_first_conv.weight[:, :3, :, :] = pretrained_weight
        
        # Initialize mask channel (option 1: average of RGB)
        new_first_conv.weight[:, 3:4, :, :] = pretrained_weight.mean(dim=1, keepdim=True)
        
        # Or option 2: small random values
        # new_first_conv.weight[:, 3:4, :, :] = torch.randn_like(
        #     new_first_conv.weight[:, 3:4, :, :]
        # ) * 0.01
        
        if first_conv.bias is not None:
            new_first_conv.bias = first_conv.bias
    
    # Replace first conv layer
    model.features[0][0] = new_first_conv
    
    return model

# =============================================================================
# Verification utilities (adapted for classification models)
# =============================================================================

def verify_pretrained_weights_classifier(
    model: nn.Module,
    variant: EfficientNetVariant = "s",
    verbose: bool = True,
) -> dict:
    """
    Verify that a classifier model has pretrained (non-random) weights.
    
    Args:
        model: The model to verify
        variant: The variant used (for comparison)
        verbose: Whether to print detailed information
    
    Returns:
        Dictionary with verification results
    """
    results = {
        "is_pretrained": False,
        "weight_stats": {},
        "random_comparison": False,
        "checks_passed": [],
        "checks_failed": [],
    }
    
    # Get feature extractor parameters (not classifier)
    feature_params = []
    for name, param in model.named_parameters():
        if "features" in name and "weight" in name:
            feature_params.append((name, param.data.clone()))
    
    if not feature_params:
        if verbose:
            print("Warning: No feature parameters found")
        return results
    
    # Compute weight statistics
    all_weights = torch.cat([p.flatten() for _, p in feature_params])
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
        print("PRETRAINED WEIGHTS VERIFICATION (EfficientNetV2)")
        print("=" * 60)
        print(f"\nFeature extractor weight statistics:")
        print(f"  Mean:       {stats['mean']:.6f}")
        print(f"  Std:        {stats['std']:.6f}")
        print(f"  Min:        {stats['min']:.6f}")
        print(f"  Max:        {stats['max']:.6f}")
        print(f"  Num params: {stats['num_params']:,}")
    
    # Check 1: Weight statistics are in expected range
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
    
    # Check 2: Compare against random initialization
    model_configs = {
        "s": efficientnet_v2_s,
        "m": efficientnet_v2_m,
        "l": efficientnet_v2_l,
    }
    
    if variant in model_configs:
        random_model = model_configs[variant](weights=None, num_classes=1000)
        
        # Compare first conv layer
        model_first_conv = None
        random_first_conv = None
        
        for name, param in model.named_parameters():
            if "features.0.0.weight" in name:
                model_first_conv = param.data
                break
        
        for name, param in random_model.named_parameters():
            if "features.0.0.weight" in name:
                random_first_conv = param.data
                break
        
        if model_first_conv is not None and random_first_conv is not None:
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


def print_model_info_classifier(model: nn.Module, variant: EfficientNetVariant = "s") -> None:
    """Print detailed model information including parameter counts."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    feature_params = sum(
        p.numel() for n, p in model.named_parameters() if "features" in n
    )
    classifier_params = sum(
        p.numel() for n, p in model.named_parameters() if "classifier" in n
    )
    
    print("=" * 60)
    print(f"MODEL INFORMATION: EfficientNetV2-{variant.upper()}")
    print("=" * 60)
    print(f"Total parameters:      {total_params:,}")
    print(f"Trainable parameters:  {trainable_params:,}")
    print(f"Feature parameters:    {feature_params:,}")
    print(f"Classifier parameters: {classifier_params:,}")
    print(f"Model size (MB):       {total_params * 4 / 1024 / 1024:.1f}")
    print("=" * 60)


# =============================================================================
# Fine-tuning utilities for EfficientNetV2
# =============================================================================

def freeze_features_train_classifier(model: nn.Module) -> None:
    """Freeze feature extractor, train only classifier head."""
    for param in model.features.parameters():
        param.requires_grad = False
    
    for param in model.classifier.parameters():
        param.requires_grad = True
    
    # Set features to eval mode to freeze batch norm stats
    model.features.eval()


def unfreeze_last_n_blocks(model: nn.Module, n: int = 2) -> None:
    """
    Unfreeze the last n blocks of the feature extractor.
    EfficientNetV2 has 7 blocks (features[0] through features[7]).
    """
    # First freeze everything
    freeze_features_train_classifier(model)
    
    # Then unfreeze last n blocks
    total_blocks = len(model.features)
    for i in range(max(0, total_blocks - n), total_blocks):
        for param in model.features[i].parameters():
            param.requires_grad = True


def create_finetuning_optimizer_classifier(
    model: nn.Module,
    feature_lr: float = 1e-5,
    classifier_lr: float = 1e-3,
    weight_decay: float = 0.01,
) -> torch.optim.Optimizer:
    """
    Create optimizer with different learning rates for features and classifier.
    
    Args:
        model: EfficientNetV2 model
        feature_lr: Learning rate for feature extractor (lower for pretrained)
        classifier_lr: Learning rate for classifier (higher for new head)
        weight_decay: Weight decay
    """
    feature_params = []
    classifier_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        if 'features' in name:
            feature_params.append(param)
        else:
            classifier_params.append(param)
    
    param_groups = []
    if feature_params:
        param_groups.append({
            'params': feature_params,
            'lr': feature_lr,
            'name': 'features',
        })
    if classifier_params:
        param_groups.append({
            'params': classifier_params,
            'lr': classifier_lr,
            'name': 'classifier',
        })
    
    print(f"Optimizer setup:")
    print(f"  Features:   {len(feature_params)} param groups, lr={feature_lr:.2e}")
    print(f"  Classifier: {len(classifier_params)} param groups, lr={classifier_lr:.2e}")
    
    return torch.optim.AdamW(param_groups, weight_decay=weight_decay)

def freeze_all_except_last_n_blocks(
    model: nn.Module, 
    n: int = 2,
    freeze_bn_stats: bool = True
) -> None:
    """
    Freeze all layers except:
    - Last n feature blocks (e.g., features[-2:] would be features[7] and features[8])
    - Classifier head (always trainable)
    
    For EfficientNetV2-Large:
    - Total blocks: features[0] through features[8] (9 blocks)
    - n=0: Train classifier only
    - n=1: Train features[8] + classifier
    - n=2: Train features[7], features[8] + classifier
    - n=3: Train features[6], features[7], features[8] + classifier
    
    Args:
        model: EfficientNetV2 model
        n: Number of feature blocks to keep trainable (from the end)
        freeze_bn_stats: If True, set frozen BatchNorm to eval mode
    """
    # 1) Freeze EVERYTHING first
    for param in model.parameters():
        param.requires_grad = False
    
    # 2) Unfreeze last n feature blocks
    total_blocks = len(model.features)  # This will be 9 for EfficientNetV2-Large
    start_idx = max(0, total_blocks - n)
    
    print(f"Total feature blocks: {total_blocks}")
    print(f"Freezing blocks: features[0] through features[{start_idx-1}]")
    print(f"Training blocks:  features[{start_idx}] through features[{total_blocks-1}]")
    
    for i in range(start_idx, total_blocks):
        for param in model.features[i].parameters():
            param.requires_grad = True
    
    # 3) Always unfreeze classifier
    for param in model.classifier.parameters():
        param.requires_grad = True
    
    # 4) Freeze batch norm statistics for frozen layers
    if freeze_bn_stats:
        # Set frozen parts to eval mode
        for i in range(start_idx):
            for module in model.features[i].modules():
                if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                    module.eval()


def print_trainable_blocks(model: nn.Module) -> None:
    """Print which blocks are trainable vs frozen with parameter counts."""
    print("="*80)
    print("TRAINABLE STATUS BY BLOCK")
    print("="*80)
    
    # Check each feature block
    for i in range(len(model.features)):
        trainable = sum(p.numel() for p in model.features[i].parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.features[i].parameters())
        
        if trainable == 0:
            status = "❄️  FROZEN"
        elif trainable == total:
            status = "🔥 TRAINABLE"
        else:
            status = "⚡ PARTIAL"
        
        print(f"features[{i}]: {status:<15} ({trainable:>12,}/{total:>12,} params)")
    
    # Check classifier
    trainable = sum(p.numel() for p in model.classifier.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.classifier.parameters())
    status = "🔥 TRAINABLE" if trainable > 0 else "❄️  FROZEN"
    print(f"classifier:  {status:<15} ({trainable:>12,}/{total:>12,} params)")
    
    # Summary
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    pct = 100 * total_trainable / total_params
    
    print("-"*80)
    print(f"TOTAL: {total_trainable:,}/{total_params:,} trainable ({pct:.2f}%)")
    print("="*80)