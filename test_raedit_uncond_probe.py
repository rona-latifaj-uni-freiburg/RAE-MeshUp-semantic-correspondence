import torch
from pathlib import Path

from src.stage2.raedit_teacher import RAEDiTTeacher

device = "cuda" if torch.cuda.is_available() else "cpu"

RAE_ROOT = Path(__file__).resolve().parent
stage1_cfg = RAE_ROOT / "configs/stage1/pretrained/DINOv2-B_256.yaml"
stage2_cfg = RAE_ROOT / "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"
stats_path = RAE_ROOT / "models/stats/dinov2/wReg_base/imagenet1k/stat.pt"
decoder_ckpt = RAE_ROOT / "models/decoders/dinov2/wReg_base/ViTXL_n08/model.pt"

@torch.no_grad()
def main(class_id=207):
    teacher = RAEDiTTeacher(
        stage1_cfg=stage1_cfg,
        stage2_cfg=stage2_cfg,
        stats_path=stats_path,
        decoder_ckpt=decoder_ckpt,
        device=device,
    ).eval()

    B,C,H,W = 1,768,16,16
    xt = torch.randn(B,C,H,W, device=teacher.device)
    t = torch.full((B,), 0.5, device=teacher.device)  # mid time
    y = torch.tensor([class_id], device=teacher.device, dtype=torch.long)

    # Conditional
    v_c = teacher.dit_wrap(xt, t, y=y)

    # Try candidate "unconditional" variants:
    candidates = []

    # (A) Null class ids that people often use
    for null_id in [1000, 1001, 0]:
        y0 = torch.tensor([null_id], device=teacher.device, dtype=torch.long)
        try:
            v_u = teacher.dit_wrap(xt, t, y=y0)
            candidates.append((f"null_id={null_id}", (v_c - v_u).abs().mean().item(), v_u.abs().mean().item()))
        except Exception as e:
            candidates.append((f"null_id={null_id} FAILED: {type(e).__name__}", None, None))

    # (B) Passing y=None (if supported)
    try:
        v_u = teacher.dit_wrap(xt, t, y=None)
        candidates.append(("y=None", (v_c - v_u).abs().mean().item(), v_u.abs().mean().item()))
    except Exception as e:
        candidates.append((f"y=None FAILED: {type(e).__name__}", None, None))

    # (C) Passing cond=None (alternate kw)
    try:
        v_u = teacher.dit_wrap(xt, t, cond=None)
        candidates.append(("cond=None", (v_c - v_u).abs().mean().item(), v_u.abs().mean().item()))
    except Exception as e:
        candidates.append((f"cond=None FAILED: {type(e).__name__}", None, None))

    print("Conditional mean abs:", v_c.abs().mean().item())
    print("Candidates (name, mean|v_c - v_u|, mean|v_u|):")
    for row in candidates:
        print("  ", row)

if __name__ == "__main__":
    main(class_id=207)
