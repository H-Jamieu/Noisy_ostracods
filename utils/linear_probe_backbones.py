"""Backbone builders for linear-probe classification (frozen encoder + trainable head)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torchvision

# ---------------------------------------------------------------------------
# DINOv3 (optional; requires local dinov3 package + weights)
# ---------------------------------------------------------------------------

try:
    import dinov3.hub.backbones as _hub_backbones

    _DINOV3_AVAILABLE = True
except ImportError:
    _DINOV3_AVAILABLE = False
    _hub_backbones = None  # type: ignore


def ensure_dinov3_importable(dinov3_repo: Optional[str]) -> None:
    if dinov3_repo:
        root = str(Path(dinov3_repo).expanduser().resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
    global _hub_backbones, _DINOV3_AVAILABLE
    try:
        import dinov3.hub.backbones as hb  # noqa: F401

        _hub_backbones = hb
        globals()["_DINOV3_AVAILABLE"] = True
    except ImportError as exc:
        raise ImportError(
            "Could not import dinov3. Add the parent of the dinov3 package to PYTHONPATH "
            "or pass --dinov3-repo pointing at the folder that contains the dinov3 package "
            "(e.g. D:\\Explores\\dinov3 if dinov3 lives at D:\\Explores\\dinov3\\dinov3)."
        ) from exc


def _load_dinov3_backbone(weights_path: Path, builder_name: str) -> nn.Module:
    if _hub_backbones is None:
        ensure_dinov3_importable(None)
    assert _hub_backbones is not None
    if not hasattr(_hub_backbones, builder_name):
        raise ValueError(f"Unknown DINOv3 builder '{builder_name}'.")
    builder = getattr(_hub_backbones, builder_name)
    model = builder(pretrained=False)
    state = torch.load(str(weights_path), map_location="cpu")
    model.load_state_dict(state)
    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model


# Copied pattern from train_sae_dinov3.py (avoid importing script side effects)
def resolve_module(root_module: nn.Module, dotted_path: str) -> nn.Module:
    current = root_module
    for segment in dotted_path.split("."):
        if not segment:
            continue
        if segment.isdigit():
            current = current[int(segment)]  # type: ignore[index]
        else:
            if not hasattr(current, segment):
                raise AttributeError(
                    f"Module {current.__class__.__name__} has no submodule '{segment}'."
                )
            current = getattr(current, segment)
    return current


class DINOv3FeatureExtractor(nn.Module):
    """Wraps a DINOv3 backbone and exposes pooled features."""

    def __init__(
        self,
        backbone: nn.Module,
        attach_layer: str = "last",
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.attach_layer = attach_layer
        self.pooling = pooling
        self._buffer = None
        self._hook = None

        if attach_layer != "last":
            target = resolve_module(self.backbone, attach_layer)
            self._hook = target.register_forward_hook(self._store_activation)

    def _store_activation(self, module, inputs, output):  # pylint: disable=unused-argument
        self._buffer = output

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.attach_layer == "last":
            feats = self.backbone(images)
        else:
            self._buffer = None
            _ = self.backbone(images)
            if self._buffer is None:
                raise RuntimeError("Forward hook did not capture features.")
            feats = self._buffer
        return self._post_process(feats)

    def _post_process(self, feats: torch.Tensor) -> torch.Tensor:
        if isinstance(feats, (tuple, list)):
            feats = feats[0]
        if feats.ndim == 4:
            feats = feats.mean(dim=(2, 3))
        elif feats.ndim == 3:
            if self.pooling == "cls":
                feats = feats[:, 0]
            else:
                feats = feats.mean(dim=1)
        return feats

    def cleanup(self) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None


class LinearProbeDINOv3(nn.Module):
    """Frozen DINOv3 features + trainable linear head."""

    def __init__(
        self,
        backbone: nn.Module,
        num_classes: int,
        attach_layer: str = "last",
        pooling: str = "mean",
    ) -> None:
        super().__init__()
        self.feature_extractor = DINOv3FeatureExtractor(backbone, attach_layer, pooling)
        device = next(backbone.parameters()).device
        with torch.no_grad():
            fdim = int(
                self.feature_extractor(torch.zeros(1, 3, 224, 224, device=device)).shape[-1]
            )
        self.head = nn.Linear(fdim, num_classes)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.feature_extractor(x)
        return self.head(feat)


def dinov3_builder_name_from_flag(model_flag: str) -> str:
    """Map CLI e.g. dinov3_vitl16 -> dinov3_vitl16 hub function name."""
    flag = model_flag.strip().lower()
    if not flag.startswith("dinov3_"):
        raise ValueError(f"Expected dinov3_* model name, got '{model_flag}'")
    return flag  # hub uses dinov3_vitl16


def build_dinov3_linear_probe(
    model_flag: str,
    weights_path: str,
    num_classes: int,
    device: torch.device,
    attach_layer: str = "last",
    pooling: str = "mean",
    dinov3_repo: Optional[str] = None,
) -> Tuple[LinearProbeDINOv3, int]:
    ensure_dinov3_importable(dinov3_repo)
    builder_name = dinov3_builder_name_from_flag(model_flag)
    wp = Path(weights_path).expanduser()
    if not wp.is_file():
        raise FileNotFoundError(f"DINOv3 weights not found: {wp}")
    backbone = _load_dinov3_backbone(wp, builder_name)
    backbone = backbone.to(device)
    probe = LinearProbeDINOv3(
        backbone, num_classes=num_classes, attach_layer=attach_layer, pooling=pooling
    ).to(device)
    fdim = probe.head.in_features
    return probe, fdim


# ---------------------------------------------------------------------------
# Torchvision: full model with replaced head, backbone frozen
# ---------------------------------------------------------------------------

def _set_trainable_head_only(model: nn.Module) -> None:
    for name, p in model.named_parameters():
        if name.startswith("fc.") or name.startswith("heads.") or name.startswith("classifier."):
            p.requires_grad = True
        else:
            p.requires_grad = False


def build_torchvision_linear_probe(
    model_name: str,
    num_classes: int,
    pretrained: bool,
) -> nn.Module:
    weights: Any = "DEFAULT" if pretrained else None
    try:
        model = torchvision.models.get_model(model_name, weights=weights, num_classes=num_classes)
    except (ValueError, TypeError) as e:
        raise ValueError(
            f"torchvision.models.get_model failed for '{model_name}'. "
            f"Check torchvision version and model name. Original error: {e}"
        ) from e
    _set_trainable_head_only(model)
    return model


def is_dinov3_model_name(name: str) -> bool:
    return name.lower().startswith("dinov3_")
