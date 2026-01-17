import torch
from pathlib import Path
from src.stage2.raedit_teacher import RAEDiTTeacher

RAE_ROOT = Path(__file__).resolve().parent
stage1_cfg = RAE_ROOT / "configs/stage1/pretrained/DINOv2-B_256.yaml"
stage2_cfg = RAE_ROOT / "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"
stats_path  = RAE_ROOT / "models/stats/dinov2/wReg_base/imagenet1k/stat.pt"
decoder_ckpt= RAE_ROOT / "models/decoders/dinov2/wReg_base/ViTXL_n08/model.pt"

@torch.no_grad()
def main(class_id=207):
    # force CPU to avoid CUDA device-side assert poisoning
    teacher = RAEDiTTeacher(
        stage1_cfg=stage1_cfg,
        stage2_cfg=stage2_cfg,
        stats_path=stats_path,
        decoder_ckpt=decoder_ckpt,
        device="cpu",
    ).eval()

    # Try to read num_classes from embedding weight if present
    num_classes = None
    for name, p in teacher.dit.named_parameters():
        if "y_embed" in name and p.dim() == 2:
            num_classes = p.shape[0]
            print("Found class embedding:", name, "shape:", tuple(p.shape))
            break
    print("num_classes guess:", num_classes)

    B,C,H,W = 1,768,16,16
    xt = torch.randn(B,C,H,W)
    t  = torch.full((B,), 0.5)
    y  = torch.tensor([class_id], dtype=torch.long)

    v_c = teacher.dit_wrap(xt, t, y=y)
    print("Conditional mean abs:", v_c.abs().mean().item())

    # Candidate "unconditional" strategies:
    candidates = []

    # (1) y=None
    try:
        v_u = teacher.dit_wrap(xt, t, y=None)
        candidates.append(("y=None", (v_c - v_u).abs().mean().item(), v_u.abs().mean().item()))
    except Exception as e:
        candidates.append((f"y=None FAILED: {type(e).__name__} {e}", None, None))

    # (2) omit y entirely (call with no y) -> not possible via dit_wrap, so skip

    # (3) use a real class as "pseudo-uncond" (NOT true uncond, but sanity check)
    for null_id in [0, 1, 2, 10, 281]:
        try:
            y0 = torch.tensor([null_id], dtype=torch.long)
            v_u = teacher.dit_wrap(xt, t, y=y0)
            candidates.append((f"y={null_id}", (v_c - v_u).abs().mean().item(), v_u.abs().mean().item()))
        except Exception as e:
            candidates.append((f"y={null_id} FAILED: {type(e).__name__}", None, None))

    print("Candidates (name, mean|v_c - v_u|, mean|v_u|):")
    for row in candidates:
        print(" ", row)

if __name__ == "__main__":
    main(class_id=207)
