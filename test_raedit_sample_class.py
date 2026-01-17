import torch
from pathlib import Path

from src.stage2.raedit_teacher import RAEDiTTeacher
from src.stage2.transport.transport import Sampler

device = "cuda" if torch.cuda.is_available() else "cpu"

RAE_ROOT = Path(__file__).resolve().parent
stage1_cfg = RAE_ROOT / "configs/stage1/pretrained/DINOv2-B_256.yaml"
stage2_cfg = RAE_ROOT / "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"
stats_path = RAE_ROOT / "models/stats/dinov2/wReg_base/imagenet1k/stat.pt"
decoder_ckpt = RAE_ROOT / "models/decoders/dinov2/wReg_base/ViTXL_n08/model.pt"

@torch.no_grad()
def main(class_id=281, steps=100):
    teacher = RAEDiTTeacher(
        stage1_cfg=stage1_cfg,
        stage2_cfg=stage2_cfg,
        stats_path=stats_path,
        decoder_ckpt=decoder_ckpt,
        device=device,
    ).eval()

    sampler = Sampler(teacher.transport)

    B, C, H, W = 1, 768, 16, 16
    z_init = torch.randn(B, C, H, W, device=teacher.device)

    # ODE sampling (deterministic)
    ode_fn = sampler.sample_ode(num_steps=steps, sampling_method="dopri5")

    y = torch.tensor([class_id], dtype=torch.long, device=teacher.device)

    # IMPORTANT: transport expects model(x,t,**kwargs) with kwargs carrying class
    zs = ode_fn(z_init, teacher.dit_wrap, y=y)   # returns list of latents across time




    # # ...

    # z_final = zs[-1]

    # # z_final is normalized latent space (because you're sampling in z_norm space)
    # z_final_denorm = teacher.guidance.denormalize(z_final)   # back to "RAE latent space"

    # # IMPORTANT: use RAE.decode(), not the bare decoder module
    # img = teacher.rae.decode(z_final_denorm).clamp(0, 1)

    # # also decode the initial noise for debugging
    # z_init_denorm = teacher.guidance.denormalize(z_init)
    # img_init = teacher.rae.decode(z_init_denorm).clamp(0, 1)

    # from torchvision.utils import save_image
    # save_image(img_init, "sample_init_noise_decoded.png")
    # save_image(img, "sample_class.png")
    # print("Saved sample_class.png", img.shape)






    from torchvision.utils import save_image
    import os

    # choose which indices to save: start, 5 intermediates, end
    num_saves = 10  # start + 5 + final
    idxs = torch.linspace(0, len(zs) - 1, steps=num_saves).long().tolist()

    os.makedirs("samples_progress", exist_ok=True)

    for i, idx in enumerate(idxs):
        z_i = zs[idx]

        # zs are in normalized latent space in your test -> denormalize first
        z_i_denorm = teacher.guidance.denormalize(z_i)

        # decode with full RAE
        img_i = teacher.rae.decode(z_i_denorm).clamp(0, 1)

        save_image(img_i, f"samples_progress/step_{i:02d}_idx{idx:03d}.png")

    print("Saved intermediate images to samples_progress/")


if __name__ == "__main__":
    # 281 = tabby cat, try dog classes like 207/208/209 etc if you want
    main(class_id=207, steps=500)
