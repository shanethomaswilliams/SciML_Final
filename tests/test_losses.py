import math
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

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
# -------------------------
# Helpers
# -------------------------

def _make_batch(device="cpu", B=2, C=2, H=16, W=16, seed=0):
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    pred = torch.randn(B, C, H, W, device=device, generator=g, requires_grad=True)
    target = torch.randint(0, C, (B, H, W), device=device, generator=g)
    return pred, target

def _assert_scalar_finite(loss):
    assert loss.ndim == 0, f"Expected scalar loss, got shape {tuple(loss.shape)}"
    assert torch.isfinite(loss).item(), f"Loss not finite: {loss}"

def _assert_has_grad(x):
    assert x.grad is not None, "Expected grad to exist"
    assert torch.isfinite(x.grad).all().item(), "Grad has NaN/Inf"

# For "better prediction => lower loss" tests:
def _pred_from_target(target, C):
    # Make logits extremely confident for the ground-truth class
    # logits: (B, C, H, W)
    oh = F.one_hot(target, C).permute(0, 3, 1, 2).float()
    return (oh * 10.0) + ((1 - oh) * -10.0)

def _pred_wrong(target, C):
    # Predict the "other" class strongly (works for C=2)
    assert C == 2
    wrong = 1 - target
    return _pred_from_target(wrong, C)

# -------------------------
# Generic loss contract tests
# -------------------------

@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("loss_ctor", [
    lambda: CrossEntropyLoss(),
    lambda: DiceLoss(),
    lambda: FocalLoss(),
    lambda: IoULoss(),
    lambda: TverskyLoss(),
    lambda: BoundaryLoss(),
])
def test_losses_scalar_finite_backward(device, loss_ctor):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    pred, target = _make_batch(device=device, B=2, C=2, H=16, W=16)
    loss_fn = loss_ctor().to(device)

    loss = loss_fn(pred, target)
    _assert_scalar_finite(loss)

    loss.backward()
    _assert_has_grad(pred)

# -------------------------
# FocalLoss specific properties
# -------------------------

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_focal_loss_decreases_for_better_predictions(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    B, C, H, W = 2, 2, 16, 16
    _, target = _make_batch(device=device, B=B, C=C, H=H, W=W)

    good = _pred_from_target(target, C).detach().requires_grad_(True)
    bad = _pred_wrong(target, C).detach().requires_grad_(True)

    loss_fn = FocalLoss(alpha=0.25, gamma=2.0).to(device)

    lg = loss_fn(good, target)
    lb = loss_fn(bad, target)

    assert lg.item() < lb.item(), f"Expected focal loss good < bad, got {lg.item()} vs {lb.item()}"

# -------------------------
# CombinedLoss correctness
# -------------------------

def test_combined_loss_matches_weighted_sum_cpu():
    pred, target = _make_batch(device="cpu", B=2, C=2, H=8, W=8)

    ce = CrossEntropyLoss()
    dice = DiceLoss()
    focal = FocalLoss()

    combo = CombinedLoss([(ce, 1.0), (dice, 0.5), (focal, 0.25)])

    total, comps = combo(pred, target, return_components=True)
    _assert_scalar_finite(total)
    assert set(comps.keys()) == {"loss_0", "loss_1", "loss_2"}

    # recompute explicitly
    expected = 1.0 * ce(pred, target) + 0.5 * dice(pred, target) + 0.25 * focal(pred, target)
    assert torch.allclose(total, expected, atol=1e-6), (total.item(), expected.item())

# -------------------------
# L2SP tests (high-signal)
# -------------------------

class TinyModel(nn.Module):
    # just enough to have named_parameters + requires_grad control
    def __init__(self):
        super().__init__()
        self.backbone = nn.Conv2d(3, 4, 3, padding=1, bias=False)
        self.classifier = nn.Conv2d(4, 2, 1, bias=False)

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x

def _snapshot(model):
    return {n: p.detach().clone() for n, p in model.named_parameters()}

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_l2sp_zero_when_weights_unchanged(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    model = TinyModel().to(device)
    # make a snapshot at "pretrained point"
    pre = _snapshot(model)

    task = CrossEntropyLoss()
    crit = L2SPLoss(task_loss=task, model=model, pretrained_state_dict=pre, alpha=1.0).to(device)

    # dummy data
    x = torch.randn(2, 3, 8, 8, device=device)
    target = torch.randint(0, 2, (2, 8, 8), device=device)
    pred = model(x)  # logits

    # all params trainable
    for p in model.parameters():
        p.requires_grad = True

    total, comps = crit(pred, target, model, return_components=True)
    _assert_scalar_finite(total)

    # since weights identical to snapshot, reg should be ~0 (numerically exact for float)
    assert abs(comps["l2sp_reg"]) < 1e-8, f"Expected ~0 reg, got {comps['l2sp_reg']}"

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_l2sp_increases_after_weight_change(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    model = TinyModel().to(device)
    pre = _snapshot(model)

    task = CrossEntropyLoss()
    crit = L2SPLoss(task_loss=task, model=model, pretrained_state_dict=pre, alpha=1.0).to(device)

    # perturb classifier weights only
    with torch.no_grad():
        model.classifier.weight.add_(0.123)

    x = torch.randn(2, 3, 8, 8, device=device)
    target = torch.randint(0, 2, (2, 8, 8), device=device)
    pred = model(x)

    for p in model.parameters():
        p.requires_grad = True

    total, comps = crit(pred, target, model, return_components=True)
    assert comps["l2sp_reg"] > 0.0, "Expected positive L2SP reg after weight change"

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_l2sp_only_counts_trainable_params(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    model = TinyModel().to(device)
    pre = _snapshot(model)

    task = CrossEntropyLoss()
    crit = L2SPLoss(task_loss=task, model=model, pretrained_state_dict=pre, alpha=1.0).to(device)

    # change BOTH backbone and classifier, but freeze backbone => reg should only come from classifier
    with torch.no_grad():
        model.backbone.weight.add_(0.5)
        model.classifier.weight.add_(0.25)

    # freeze backbone params
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True

    x = torch.randn(2, 3, 8, 8, device=device)
    target = torch.randint(0, 2, (2, 8, 8), device=device)
    pred = model(x)

    total, comps = crit(pred, target, model, return_components=True)
    assert comps["num_regularized_layers"] == 1, f"Expected only 1 layer regularized, got {comps['num_regularized_layers']}"
    assert comps["l2sp_reg"] > 0.0

@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_l2sp_device_mismatch_does_not_crash_when_moved(device):
    """
    This catches the classic bug:
    - model moved to cuda
    - L2SPLoss buffers still on cpu
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    model = TinyModel().to(device)
    pre = _snapshot(model)

    task = CrossEntropyLoss()
    crit = L2SPLoss(task_loss=task, model=model, pretrained_state_dict=pre, alpha=0.1)

    # The key: move criterion to the same device
    crit = crit.to(device)

    x = torch.randn(2, 3, 8, 8, device=device)
    target = torch.randint(0, 2, (2, 8, 8), device=device)
    pred = model(x)

    # should not throw
    loss = crit(pred, target, model)
    _assert_scalar_finite(loss)
