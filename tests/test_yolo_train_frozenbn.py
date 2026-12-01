"""GPU-free tests for src.detect.yolo_train._freeze_bn_cb (FrozenBN hook logic).

Run:  python -m pytest tests/test_yolo_train_frozenbn.py -v

Validates the ② FrozenBN mechanism without touching CUDA: the callback must
set ALL BatchNorm2d layers to eval (freeze running stats) regardless of the
module tree depth, and leave non-BN layers in train mode. The actual
ultralytics callback registration + training is GPU-deferred.
"""
from __future__ import annotations

import pytest

# This one tests real torch.nn module-tree behaviour, so it needs torch (CPU
# build is enough — no CUDA). The CI contract layer stays torch-free; this
# file simply skips where torch is not installed.
pytest.importorskip("torch", reason="FrozenBN hook is tested against real nn.Module objects")

import torch.nn as nn  # noqa: E402

from src.detect.yolo_train import _freeze_bn_cb


class _FakeTrainer:
    """Minimal stand-in: ultralytics callbacks receive a trainer with .model."""
    def __init__(self, model: nn.Module) -> None:
        self.model = model


def _toy_model() -> nn.Module:
    # Conv-BN-ReLU stack + a nested Sequential with its own BN, mirroring a
    # YOLO backbone's module tree depth (BN at multiple nesting levels).
    return nn.Sequential(
        nn.Conv2d(3, 8, 3),
        nn.BatchNorm2d(8),
        nn.Sequential(
            nn.Conv2d(8, 16, 3),
            nn.BatchNorm2d(16),
        ),
        nn.AdaptiveAvgPool2d(1),
    )


def test_freeze_bn_sets_all_bn_to_eval() -> None:
    model = _toy_model()
    model.train()
    # sanity: BN starts in train mode
    bn_modules = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(bn_modules) == 2
    assert all(m.training for m in bn_modules)

    _freeze_bn_cb(_FakeTrainer(model))

    assert all(not m.training for m in bn_modules), "some BN not frozen"


def test_freeze_bn_leaves_non_bn_in_train() -> None:
    model = _toy_model()
    model.train()
    _freeze_bn_cb(_FakeTrainer(model))
    # Conv layers must still train (weights unfrozen — only BN *stats* freeze)
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    assert all(m.training for m in convs), "non-BN layers should stay in train mode"


def test_freeze_bn_idempotent() -> None:
    """Calling twice (as happens each batch) is a no-op after the first."""
    model = _toy_model()
    model.train()
    _freeze_bn_cb(_FakeTrainer(model))
    _freeze_bn_cb(_FakeTrainer(model))
    bn_modules = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    assert all(not m.training for m in bn_modules)


def test_freeze_bn_handles_no_bn() -> None:
    """A model with no BN (edge case) must not raise."""
    model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.AdaptiveAvgPool2d(1))
    model.train()
    _freeze_bn_cb(_FakeTrainer(model))  # must not raise
