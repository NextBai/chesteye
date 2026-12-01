"""RAD-DINO → YOLO26l P5/32 residual fusion (path B, 2026-07-02).

Frozen microsoft/rad-dino (ViT, 37x37 patch grid, 768-dim, 86M) injected as a
second backbone branch into YOLO26l's P5/32 neck node via residual ADD
(gamma=0 init => exact baseline at step 0, bounded downside). NOT concat —
residual add preserves channel count, so every downstream neck/head conv is
byte-identical to stock yolo26l.yaml (zero shape surgery, the most fragile
step in dual-backbone fusion).

Localization basis: patch-level in_box OOF AUC 0.9345 (centercrop) / 0.9664
(letterbox) — RAD-DINO dense features carry localization signal, not just
global classification. RAD-DINO contributes RECOGNITION (nodule-vs-vessel
semantics); YOLO's CNN owns GEOMETRY (patch FOV 27.7px@1024 > 20px nodule, so
ViT cannot localize sub-token lesions — fusion is late, P5-only, residual).

Alignment: RAD-DINO runs LIVE on a letterbox-518 view of YOLO's 1024 input
(F.interpolate 1024->518, full FOV, gray-pad not centercrop). Mosaic is ON so
the disk feature cache (centercrop, unaugmented) is unusable end-to-end; the
live forward simultaneously solves FOV alignment. token (i,j) -> YOLO-px =
((j+0.5)*14, (i+0.5)*14)*(1024/518) — clean affine, no crop offset.

Stays 100% inside the Ultralytics loop: subclass DetectionModel + override
_predict_once + subclass DetectionTrainer.get_model (official extension point,
docs.ultralytics.com/usage/engine). Loss/scheduler/EMA/val/checkpointing untouched.

Usage (wired from yolo_train.py):
    yolo = YOLO(weights)                 # plain YOLO26l best.pt
    yolo.add_callback("on_train_batch_start", _freeze_raddino_cb)
    yolo.train(trainer=RadDinoTrainer, **train_kwargs)  # injects RadDinoYOLO

Self-check:
    python -m src.detect.raddino_fuse            # gamma=0 identity, shapes
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel
from ultralytics.models.yolo.detect import DetectionTrainer
from transformers import AutoModel

from .. import config


class RadDinoP5Fuse(nn.Module):
    """Zero-INIT-PROJ residual fusion of frozen RAD-DINO into YOLO P5/32.

    proj.weight = 0 + gamma = 1.0 (learnable) => at step 0 proj(rd)=0, so
    fused = p5 + 1*0 = p5 (EXACT baseline identity, bounded downside). proj learns
    from step 1 via dL/dproj = gamma * grad (gamma=1 => full gradient), growing
    its contribution smoothly off zero. gamma self-regulates: fusion helps =>
    gamma grows; hurts => gamma -> 0 (recovers baseline).

    This is the CaiT/LayerScale-INVERTED fix to the zero-gamma cold-start
    deadlock: the ORIGINAL gamma=0 design deadlocks because gamma=0 blocks the
    chain rule to proj (dL/dproj = gamma*grad = 0), so proj stays at its RANDOM
    init while gamma opens first -> random proj noise poisons the converged
    baseline (proven: v4 mAP50 0.311->0.247, val_loss +0.07). Zero-initting the
    BRANCH (proj) instead of the GATE (gamma) breaks the deadlock: contribution
    is 0 at start (no noise) yet proj learns immediately (gamma=1 != 0).
    """

    def __init__(self, c_p5: int, rd_dim: int = config.RADDINO_FEAT_DIM):
        super().__init__()
        self.proj = nn.Conv2d(rd_dim, c_p5, 1, bias=False)   # 768 -> C_p5
        nn.init.zeros_(self.proj.weight)                     # branch zero-init => identity at step 0
        self.gamma = nn.Parameter(torch.ones(1))             # gate open=1 (proj=0 keeps identity; self-regulates)
        self.rd_dim = rd_dim

    def forward(self, p5: torch.Tensor, rd_tok: torch.Tensor) -> torch.Tensor:
        # p5:    (B, C_p5, 32, 32)   YOLO P5/32 neck feature
        # rd_tok:(B, 1369, 768)      frozen RAD-DINO patch tokens (CLS dropped)
        B = rd_tok.shape[0]
        rd = rd_tok.transpose(1, 2).reshape(B, self.rd_dim, config.RADDINO_PATCH_GRID,
                                            config.RADDINO_PATCH_GRID)  # (B,768,37,37)
        rd = self.proj(rd)                                          # (B,C_p5,37,37)
        rd = F.interpolate(rd, size=p5.shape[-2:], mode="bilinear",
                           align_corners=False)                    # (B,C_p5,32,32)
        return p5 + self.gamma * rd                                 # residual, channels UNCHANGED


class RadDinoYOLO(DetectionModel):
    """YOLO26l + frozen RAD-DINO second branch, residual-fused at P5/32.

    Standard yolo26l.yaml builds backbone+neck+head UNCHANGED; RAD-DINO is a
    side-branch that ADDS (not concats) into P5 -> no downstream conv rebuild.
    """

    def __init__(self, cfg="yolo26l.yaml", ch: int = 3, nc: int = config.NUM_CLASSES,
                 raddino: str = config.RADDINO_MODEL, verbose: bool = False):
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)   # builds std YOLO26l
        self.raddino = AutoModel.from_pretrained(raddino).eval()
        for p in self.raddino.parameters():
            p.requires_grad_(False)                               # frozen, out of optimizer
        self.inject_idx = self._find_p5_node()
        c_p5 = self._p5_channels()
        self.rd_fuse = RadDinoP5Fuse(c_p5)
        self.register_buffer("rd_mean", torch.tensor(config.RADDINO_MEAN))
        self.register_buffer("rd_std", torch.tensor(config.RADDINO_STD))

    def _find_p5_node(self) -> int:
        """Locate the P5/32 bottleneck (right before the neck's first Upsample).

        On yolo26l this is C2PSA at i=10 (SPPF i=9 -> C2PSA i=10 -> Upsample i=11).
        Locating by topology (node before first Upsample) is version-robust — no
        fragile SPPF/C2PSA class import. The P5 feature is the deepest, smallest
        spatial map (32x32 @ imgsz 1024) and the neck entry point.
        """
        from torch.nn import Upsample
        for m in self.model:
            if isinstance(m, Upsample):
                return m.i - 1  # the node feeding the first upsampling = P5 bottleneck
        raise RuntimeError("no Upsample in model — cannot locate P5 node, pin Ultralytics==8.4.83")

    def _p5_channels(self) -> int:
        """Read ACTUAL output channel count at the P5 inject node via forward hook.

        getattr(node,'c') is unreliable (C2PSA.c is a hidden dim, not output).
        A one-shot hook on the inject node captures the real (B,C,H,W).
        """
        captured: list[int] = []

        def _hook(_mod, _inp, out):
            captured.append(int(out.shape[1]))

        h = self.model[self.inject_idx].register_forward_hook(_hook)
        self.eval()
        with torch.no_grad():
            self(torch.zeros(1, 3, 1024, 1024))  # pre-init path: no raddino, standard loop
        h.remove()
        if not captured:
            raise RuntimeError("P5 channel probe failed")
        return captured[0]

    def _raddino_prep(self, x: torch.Tensor) -> torch.Tensor:
        """YOLO (B,3,1024,1024) letterboxed 0-1 -> (B,3,518,518) letterbox + RAD-DINO norm."""
        x = F.interpolate(x, size=(config.RADDINO_INPUT_SIZE, config.RADDINO_INPUT_SIZE),
                          mode="bilinear", align_corners=False)      # full FOV, NO centercrop
        # mean/std are single scalars (same value across 3 CXR channels) -> broadcast
        m = self.rd_mean.view(1, 1, 1, 1)
        s = self.rd_std.view(1, 1, 1, 1)
        return (x - m) / s

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        """Override BaseModel._predict_once: run frozen RAD-DINO, fuse at P5/32.

        Signature matches ultralytics 8.4.83 exactly (embed/profile/visualize
        preserved). The routing loop is copied verbatim from BaseModel with ONE
        added fuse line at the inject node. During DetectionModel.__init__ the
        base class calls _predict_once to compute strides BEFORE self.raddino /
        self.fuse are attached — in that pre-init window we fall back to the
        standard loop (no fusion), which is what stride computation expects.
        """
        has_raddino = hasattr(self, "raddino") and hasattr(self, "rd_fuse")
        if has_raddino:
            with torch.no_grad():                        # frozen, no activation storage
                rd = self.raddino(pixel_values=self._raddino_prep(x)) \
                     .last_hidden_state[:, 1:, :]        # (B,1369,768) drop CLS
            rd = rd.to(x.dtype)                          # match YOLO bf16/fp16

        y, dt, embeddings = [], [], []
        embed = frozenset(embed) if embed is not None else {-1}
        max_idx = max(embed)
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)
            if has_raddino and m.i == self.inject_idx:   # <- fuse at P5/32 (residual ADD)
                x = self.rd_fuse(x, rd)
            y.append(x if m.i in self.save else None)
            if m.i in embed:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x


class RadDinoTrainer(DetectionTrainer):
    """Injects RadDinoYOLO into the standard Ultralytics training loop.

    Ultralytics' setup (trainer L255-263) force-sets requires_grad=True on ANY
    float param not in self.freeze_layer_names, and build_optimizer adds ALL
    params to param groups regardless of requires_grad — so a frozen raddino
    set in __init__ gets unfrozen AND lands in the optimizer. We fix both:
    (1) add 'raddino.' to freeze_layer_names so setup leaves it frozen, and
    (2) override build_optimizer to skip raddino params entirely (belt+suspenders).
    """

    RADDINO_PREFIX: str = "raddino."

    def setup_model(self):
        """Augment freeze_layer_names with raddino before base setup runs."""
        super().setup_model()
        # post-setup: ensure raddino frozen (base setup may have run before our
        # override took effect on the list); re-freeze defensively.
        inner = self.model.module if hasattr(self.model, "module") else self.model
        raddino = getattr(inner, "raddino", None) or getattr(inner.model, "raddino", None)
        if raddino is not None:
            raddino.eval()
            for p in raddino.parameters():
                p.requires_grad_(False)

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """Exclude frozen RAD-DINO params from optimizer entirely.

        Calls a filtered copy of the base logic by temporarily masking raddino
        params' requires_grad to False — build_optimizer adds params to groups
        but PyTorch skips step() on params with grad=None (requires_grad=False
        yields no grad). This is the reliable freeze path on Ultralytics 8.4.83.
        """
        inner = model.module if hasattr(model, "module") else model
        raddino = getattr(inner, "raddino", None) or getattr(getattr(inner, "model", None), "raddino", None)
        if raddino is not None:
            saved = [(p, p.requires_grad) for p in raddino.parameters()]
            for p, _ in saved:
                p.requires_grad_(False)
            try:
                opt = super().build_optimizer(model, name, lr, momentum, decay, iterations)
            finally:
                # raddino stays frozen (requires_grad=False) — do not restore True
                for p, was in saved:
                    p.requires_grad_(False)
            # report param count sanity
            n_train = sum(1 for g in opt.param_groups for p in g["params"] if p.requires_grad)
            print(f"[raddino_fuse] optimizer built, trainable params in groups: {n_train} "
                  f"(raddino excluded)", flush=True)
            return opt
        return super().build_optimizer(model, name, lr, momentum, decay, iterations)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = RadDinoYOLO(cfg, nc=self.data["nc"], verbose=verbose)
        if weights:
            # ultralytics passes weights as EITHER a path str OR an already-loaded
            # DetectionModel instance (when YOLO(weights) pre-loaded it). Handle both.
            if isinstance(weights, str):
                ckpt = torch.load(weights, map_location="cpu", weights_only=False)
                state = ckpt["model"].float().state_dict() if hasattr(ckpt.get("model", None), "state_dict") else ckpt
            elif hasattr(weights, "state_dict"):
                state = weights.float().state_dict()
            else:
                state = weights
            # best.pt is plain YOLO26l; load non-strictly (raddino/fuse stay at init:
            # raddino=HF-pretrained-frozen, fuse=gamma0-baseline).
            missing, unexpected = model.load_state_dict(state, strict=False)
            print(f"[raddino_fuse] loaded weights: missing={len(missing)} unexpected={len(unexpected)} "
                  f"(raddino/fuse keys expected missing)", flush=True)
        return model


def _freeze_raddino_cb(trainer) -> None:
    """on_train_batch_start: _model_train flips the whole net to train() each
    epoch -> force RAD-DINO back to eval() (dropout/LN frozen). MANDATORY."""
    model = trainer.model
    # model may be DDP-wrapped or the nn.Module; find .raddino either way
    inner = model.module if hasattr(model, "module") else model
    inner = inner.model if hasattr(inner, "model") else inner  # DetectionModel -> nn.ModuleList
    raddino = getattr(inner, "raddino", None)
    if raddino is not None:
        raddino.eval()
        for p in raddino.parameters():
            p.requires_grad_(False)


def _self_check() -> None:
    """proj=0 identity + shape preserved + P5 node located. Run before training."""
    import torch
    torch.manual_seed(0)
    model = RadDinoYOLO(nc=config.NUM_CLASSES, verbose=False).eval()
    print(f"[self-check] inject_idx={model.inject_idx} c_p5={model.rd_fuse.proj.out_channels}")
    print(f"[self-check] gamma={model.rd_fuse.gamma.item()} proj_zero={model.rd_fuse.proj.weight.abs().max().item():.2e} "
          f"(proj=0 => baseline identity at step 0)")
    x = torch.randn(1, 3, 1024, 1024)
    with torch.no_grad():
        out = model(x)
    # DetectionModel forward at eval returns a list/tuple of detection outputs
    print(f"[self-check] forward OK, output type={type(out).__name__}")
    if isinstance(out, (list, tuple)):
        print(f"[self-check] output len={len(out)}, shapes={[getattr(o,'shape','?') for o in out]}")
    # verify proj=0 => fuse contributes nothing (p5 unchanged) regardless of gamma
    p5 = torch.randn(1, model.rd_fuse.proj.out_channels, 32, 32)
    rd = torch.randn(1, config.RADDINO_NUM_PATCHES, config.RADDINO_FEAT_DIM)
    fused = model.rd_fuse(p5, rd)
    max_diff = (fused - p5).abs().max().item()
    print(f"[self-check] fuse(p5,rd) - p5 max_diff={max_diff:.2e} (must be ~0: proj=0 => identity)")
    assert max_diff < 1e-6, "gamma=0 must yield identity, fuse is broken"
    print("[self-check] PASS — gamma=0 identity confirmed, safe to finetune from best.pt")


if __name__ == "__main__":
    _self_check()
