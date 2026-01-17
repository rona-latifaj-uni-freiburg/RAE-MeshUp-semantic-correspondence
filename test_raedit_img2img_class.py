import os
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from src.stage2.raedit_teacher import RAEDiTTeacher

device = "cuda" if torch.cuda.is_available() else "cpu"

RAE_ROOT = Path(__file__).resolve().parent
stage1_cfg = RAE_ROOT / "configs/stage1/pretrained/DINOv2-B_256.yaml"
stage2_cfg = RAE_ROOT / "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"
stats_path = RAE_ROOT / "models/stats/dinov2/wReg_base/imagenet1k/stat.pt"
decoder_ckpt = RAE_ROOT / "models/decoders/dinov2/wReg_base/ViTXL_n08/model.pt"


def load_image(path: str, size: int = 224) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    tfm = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),  # [0,1]
        ]
    )
    return tfm(img).unsqueeze(0)

from torchdiffeq import odeint

def dopri5_from_xt(teacher, x_t, t_scalar, t0, model, y, steps=200):
    """
    Integrate from t=t_scalar down to t=t0 using dopri5, with the SAME reverse-time convention
    you used for Euler: evaluate drift at (1 - t).
    """
    drift_body = teacher.transport.get_drift()

    # We will integrate in variable s = t (actual t you are stepping through),
    # from s=t_scalar to s=t0 (descending).
    ts = torch.linspace(t_scalar, t0, steps=steps, device=teacher.device, dtype=x_t.dtype)

    def f(s, x):
        # odeint expects signature f(t, x)
        # your reverse-time rule: use drift(x, 1 - t)
        t_vec = torch.full((x.shape[0],), s, device=teacher.device, dtype=x.dtype)
        t_for_model = torch.ones_like(t_vec) * (1.0 - t_vec)
        v = drift_body(x, t_for_model, model, y=y)
        return v

    # odeint returns [len(ts), B, C, H, W]
    xs = odeint(f, x_t, ts, method="dopri5", rtol=1e-3, atol=1e-6)
    return xs


class CFGWrap(torch.nn.Module):
    """
    Efficient classifier-free guidance wrapper.
    Assumes the underlying model signature: model(x, t, y=...)
    """
    def __init__(self, dit_wrap, cfg_scale=6.0, null_class=None):
        super().__init__()
        self.dit_wrap = dit_wrap
        self.cfg_scale = float(cfg_scale)
        self.null_class = null_class

    def forward(self, xt, t, y=None, cond=None):
        y = y if y is not None else cond
        if y is None:
            raise ValueError("CFGWrap needs a conditional label y (target class).")

        B = xt.shape[0]

        # Make unconditional labels
        if self.null_class is None:
            # Try true unconditional if supported
            try:
                v_u = self.dit_wrap(xt, t, y=None)
                v_c = self.dit_wrap(xt, t, y=y)
                return v_u + self.cfg_scale * (v_c - v_u)
            except Exception as e:
                raise RuntimeError(
                    "Model does not accept y=None. Provide null_class that the model was trained with."
                ) from e

        # Batched unconditional+conditional in one pass
        y_null = torch.full((B,), int(self.null_class), device=y.device, dtype=y.dtype)
        xt_in = torch.cat([xt, xt], dim=0)
        t_in = torch.cat([t, t], dim=0) if t.ndim == 1 else torch.cat([t, t], dim=0)
        y_in = torch.cat([y_null, y], dim=0)

        v = self.dit_wrap(xt_in, t_in, y=y_in)
        v_u, v_c = v.chunk(2, dim=0)

        return v_u + self.cfg_scale * (v_c - v_u)


@torch.no_grad()
def decode_z_norm(teacher: RAEDiTTeacher, z_norm: torch.Tensor) -> torch.Tensor:
    # Decode using the *safe* route: denorm -> teacher.decode_latent (RAE handles shaping)
    z = teacher.guidance.denormalize(z_norm)
    x = teacher.decode_latent(z)
    return x.clamp(0, 1)


@torch.no_grad()
def main(
    image_path: str = "cat.jpg",
    target_class: int = 207,
    strength: float = 0.6,     # interpreted as "how noisy" by choosing a larger t
    steps: int = 200,
    save_n: int = 20,
    cfg_scale: float = 6.0,
    null_class: int = 1000,
    outdir: str = "img2img_class_out",
):
    os.makedirs(outdir, exist_ok=True)

    teacher = RAEDiTTeacher(
        stage1_cfg=stage1_cfg,
        stage2_cfg=stage2_cfg,
        stats_path=stats_path,
        decoder_ckpt=decoder_ckpt,
        device=device,
    ).eval()

    def infer_num_classes(m):
        # tries common attribute names; adjust if your dit_wrap exposes differently
        for attr in ["num_classes", "n_classes", "n_class", "classes"]:
            if hasattr(m, attr):
                v = getattr(m, attr)
                if isinstance(v, int):
                    return v
        # sometimes model is at m.model
        if hasattr(m, "model"):
            return infer_num_classes(m.model)
        return None

    num_classes = infer_num_classes(teacher.dit_wrap)
    print("dit_wrap num_classes:", num_classes)

    # -----------------------
    # 1) Load input
    # -----------------------
    rgb = load_image(image_path, size=224).to(teacher.device)
    save_image(rgb, f"{outdir}/00_input.png")

    # -----------------------
    # 2) Encode to x1 (normalized latent)
    # -----------------------
    z = teacher.encode_image(rgb)                  # (1,768,16,16)
    x1 = teacher.guidance.normalize(z)             # normalized "data" latent

    # Scan t to find a start that is truly "destroyed"
    cands = [0.50, 0.65, 0.75, 0.85, 0.92, 0.96, 0.98]
    t0, t1 = teacher.transport.check_interval(
        teacher.transport.train_eps,
        teacher.transport.sample_eps,
        sde=False,
        eval=True,
        reverse=False,
        last_step_size=0.0,
    )

    for s in cands:
        t_scalar = t0 + (t1 - t0) * s
        t = torch.full((1,), t_scalar, device=teacher.device, dtype=x1.dtype)
        x0 = torch.randn_like(x1)
        _, xt, _ = teacher.transport.path_sampler.plan(t, x0, x1)
        save_image(decode_z_norm(teacher, xt), f"{outdir}/scan_xt_s={s:.2f}.png")
        print("scan", s, "mse_to_x1", torch.mean((xt-x1)**2).item())

    save_image(decode_z_norm(teacher, x1), f"{outdir}/_sanity_x1_recon.png")

    # -----------------------
    # 3) Choose a time t and construct x_t using the SAME path as training
    # -----------------------
    # Map strength in [0,1] to a t in [t0,t1]
    t0, t1 = teacher.transport.check_interval(
        teacher.transport.train_eps,
        teacher.transport.sample_eps,
        sde=False,
        eval=True,
        reverse=False,
        last_step_size=0.0,
    )
    t_scalar = t0 + (t1 - t0) * float(strength)
    t = torch.full((x1.shape[0],), t_scalar, device=teacher.device, dtype=x1.dtype)

    # x0 ~ N(0,1) is the "noise endpoint" in this transport formulation
    x0 = torch.randn_like(x1)

    # plan() returns (t_used, x_t, u_t) for the chosen path
    # NOTE: we ignore u_t here; we just want x_t.
    _, x_t, _ = teacher.transport.path_sampler.plan(t, x0, x1)

    save_image(decode_z_norm(teacher, x_t), f"{outdir}/01_xt_start.png")

    # -----------------------
    # 4) Model (CFG optional)
    # -----------------------
    assert 0 <= target_class <= 1000, "target_class looks out of expected range"
    y = torch.tensor([target_class], dtype=torch.long, device=teacher.device)

    if cfg_scale is not None and cfg_scale > 0:
        model = CFGWrap(teacher.dit_wrap, cfg_scale=cfg_scale, null_class=null_class).to(teacher.device)
        print(f"Using CFG: scale={cfg_scale}, null_class={null_class}")
    else:
        model = teacher.dit_wrap
        print("CFG disabled.")

    # print(f"t_scalar={t_scalar:.6f}, integrating reverse with {steps} steps, saving every {save_every} steps")

    xs = dopri5_from_xt(
        teacher=teacher,
        x_t=x_t,
        t_scalar=t_scalar,
        t0=t0,
        model=model,   # CFGWrap or teacher.dit_wrap
        y=y,
        steps=steps,
    )

    # xs shape: [T, B, C, H, W]
    # Save intermediates:
    save_every = max(1, xs.shape[0] // save_n)
    for i in range(0, xs.shape[0], save_every):
        save_image(decode_z_norm(teacher, xs[i]), f"{outdir}/{i:03d}_step.png")

    x_final = xs[-1]
    save_image(decode_z_norm(teacher, x_final), f"{outdir}/99_output.png")
    print("Saved outputs to:", outdir)


if __name__ == "__main__":
    main(
        image_path="cat_2.png",
        target_class=207,
        strength=0.8,
        steps=500,
        save_n=3,
        cfg_scale=16.0,
        null_class=1000,
        outdir="img2img_",
    )




















# import os
# import math
# import torch
# from pathlib import Path
# from PIL import Image
# from torchvision import transforms
# from torchvision.utils import save_image

# from torchdiffeq import odeint  # make sure torchdiffeq is installed

# from src.stage2.raedit_teacher import RAEDiTTeacher

# device = "cuda" if torch.cuda.is_available() else "cpu"

# RAE_ROOT = Path(__file__).resolve().parent
# stage1_cfg = RAE_ROOT / "configs/stage1/pretrained/DINOv2-B_256.yaml"
# stage2_cfg = RAE_ROOT / "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"
# stats_path = RAE_ROOT / "models/stats/dinov2/wReg_base/imagenet1k/stat.pt"
# decoder_ckpt = RAE_ROOT / "models/decoders/dinov2/wReg_base/ViTXL_n08/model.pt"

# def load_image(path, size=224):
#     img = Image.open(path).convert("RGB")
#     tfm = transforms.Compose([
#         transforms.Resize((size, size)),
#         transforms.ToTensor(),  # [0,1]
#     ])
#     return tfm(img).unsqueeze(0)

# @torch.no_grad()
# def decode_z_norm(teacher, z_norm):
#     # denorm -> decode with full RAE (safer than calling decoder directly)
#     z = teacher.guidance.denormalize(z_norm)
#     x = teacher.rae.decode(z).clamp(0, 1)
#     return x

# def main(
#     image_path="cat.jpg",
#     target_class=207,   # pick a dog class
#     strength=0.1,       # 0 = keep image (almost), 1 = very noisy (big change)
#     steps=100,
#     save_n=20,
#     outdir="img2img_class_out",
# ):
#     os.makedirs(outdir, exist_ok=True)

#     teacher = RAEDiTTeacher(
#         stage1_cfg=stage1_cfg,
#         stage2_cfg=stage2_cfg,
#         stats_path=stats_path,
#         decoder_ckpt=decoder_ckpt,
#         device=device,
#     ).eval()

#     # ---- load and encode ----
#     rgb = load_image(image_path, size=224).to(teacher.device)
#     z = teacher.encode_image(rgb)                # decoder-space latent
#     x1 = teacher.guidance.normalize(z)           # normalized latent (stage2 space)

#     # ---- build noisy latent using the SAME path as training ----
#     # Map strength -> t_start:
#     #   strength=0 -> t_start close to 1 (very close to x1)
#     #   strength=1 -> t_start close to 0 (close to pure noise)
#     t_raw = float(strength)
#     t_raw = min(max(t_raw, 0.0), 1.0)

#     # Apply the same time-warp used in training/sample():
#     shift = float(teacher.transport.time_dist_shift)
#     t_start = shift * t_raw / (1.0 + (shift - 1.0) * t_raw)
#     t_start = float(t_start)

#     B = x1.shape[0]
#     x0 = torch.randn_like(x1)                   # noise endpoint
#     t_tensor = torch.full((B,), t_start, device=teacher.device, dtype=x1.dtype)

#     # plan() returns (t, xt, ut) in this repo
#     t_planned, x_t_start, _ = teacher.transport.path_sampler.plan(t_tensor, x0, x1)

#     save_image(decode_z_norm(teacher, x1), f"{outdir}/_sanity_x1_recon.png")
#     save_image(decode_z_norm(teacher, x_t_start), f"{outdir}/_sanity_xt_start.png")
#     print("Saved sanity recon + xt_start")


#     # ---- ODE integrate from t_start -> t_end (near 1) ----
#     # Use same interval logic as transport uses for evaluation:
#     t0, t1 = teacher.transport.check_interval(
#         teacher.transport.train_eps,
#         teacher.transport.sample_eps,
#         sde=False,
#         eval=True,
#         reverse=False,
#         last_step_size=0.0,
#     )
#     # We want to start at max(t_start, t0)
#     t_begin = max(t_start, float(t0))
#     t_end = float(t1)

#     # Fixed time grid so you get meaningful intermediate frames:
#     ts = torch.linspace(t_begin, t_end, steps=steps, device=teacher.device, dtype=x1.dtype)
#     # try reversing:
#     ts = torch.flip(ts, dims=[0])


#     y = torch.tensor([target_class], dtype=torch.long, device=teacher.device)

#     # drift function: odeint wants f(t, x)
#     drift_body = teacher.transport.get_drift()
#     def f(t_scalar, x):
#         # t_scalar is a scalar tensor; expand to batch
#         t_vec = torch.full((x.shape[0],), t_scalar, device=x.device, dtype=x.dtype)
#         return drift_body(x, t_vec, teacher.dit_wrap, y=y)

#     xs = odeint(f, x_t_start, ts, method="dopri5", atol=1e-6, rtol=1e-3)  # [T,B,C,H,W]
#     z_out = xs[-1]

#     # ---- decode + save ----
#     save_image(rgb, f"{outdir}/00_input.png")

#     out = decode_z_norm(teacher, z_out)
#     save_image(out, f"{outdir}/99_output.png")

#     # save intermediates
#     idxs = torch.linspace(0, xs.shape[0] - 1, steps=save_n).long().tolist()
#     for k, idx in enumerate(idxs):
#         img_k = decode_z_norm(teacher, xs[idx])
#         save_image(img_k, f"{outdir}/prog_{k:02d}_idx{idx:03d}.png")

#     print(f"Saved to {outdir}/")
#     print(f"t_start(raw={t_raw:.3f} -> warped={t_start:.3f}), integrate [{t_begin:.3f} -> {t_end:.3f}]")

# if __name__ == "__main__":
#     main()
