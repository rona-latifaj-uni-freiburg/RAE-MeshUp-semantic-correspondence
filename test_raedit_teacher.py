# test_raedit_teacher.py

import torch
from pathlib import Path

from stage2.raedit_teacher import RAEDiTTeacher

if __name__ == "__main__":
    RAE_ROOT = Path(__file__).resolve().parent

    stage1_cfg = RAE_ROOT / "configs/stage1/pretrained/DINOv2-B_256.yaml"
    stage2_cfg = RAE_ROOT / "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"
    stats_path = RAE_ROOT / "models/stats/dinov2/wReg_base/imagenet1k/stat.pt"
    decoder_ckpt = RAE_ROOT / "models/decoders/dinov2/wReg_base/ViTXL_n08/model.pt"

    teacher = RAEDiTTeacher(
        stage1_cfg=stage1_cfg,
        stage2_cfg=stage2_cfg,
        stats_path=stats_path,
        decoder_ckpt=decoder_ckpt,
        device="cuda",
    )

    # dummy test: encode/decode + velocity
    B = 1
    x = torch.randn(B, 3, 224, 224)  # in practice: real preprocessed image

    with torch.no_grad():
        z = teacher.encode_image(x)
        print("latent shape:", tuple(z.shape))  # expect (1,768,16,16)

        x_rec = teacher.decode_latent(z)
        print("recon shape:", tuple(x_rec.shape))  # e.g. (1,3,256,256)

        z_t = torch.randn_like(z)
        t = torch.tensor([50], dtype=torch.long)
        y = torch.tensor([281], dtype=torch.long)  # tabby cat

        v_hat = teacher.predict_velocity(z_t, t, y)
        print("v_hat shape:", tuple(v_hat.shape))  # (1,768,16,16)
