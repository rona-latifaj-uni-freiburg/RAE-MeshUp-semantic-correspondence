import torch
from pathlib import Path

from src.stage2.raedit_teacher import RAEDiTTeacher

RAE_ROOT = Path(__file__).resolve().parent

device = "cuda" if torch.cuda.is_available() else "cpu"

teacher = RAEDiTTeacher(
    stage1_cfg = RAE_ROOT / "configs/stage1/pretrained/DINOv2-B_256.yaml",
    stage2_cfg = RAE_ROOT / "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml",
    stats_path = RAE_ROOT / "models/stats/dinov2/wReg_base/imagenet1k/stat.pt",
    decoder_ckpt = RAE_ROOT / "models/decoders/dinov2/wReg_base/ViTXL_n08/model.pt",
    device=device,
)

rgb = torch.rand(1, 3, 224, 224, device=teacher.device, requires_grad=True)
class_id = torch.tensor([281], device=teacher.device, dtype=torch.long)

rt = teacher.SDS(rgb, class_id)
rt["loss_sds"].backward()

print("loss:", float(rt["loss_sds"].detach().cpu()))
print("grad mean abs:", float(rgb.grad.abs().mean().detach().cpu()))
print("grad max abs:", float(rgb.grad.abs().max().detach().cpu()))
