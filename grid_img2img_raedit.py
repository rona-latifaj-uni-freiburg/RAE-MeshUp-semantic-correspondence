"""
grid_img2img_raedit.py

Runs a sweep over (strength, steps, cfg_scale) for class-conditional img2img
using your existing RAEDiTTeacher + transport + dopri5_from_xt (with 1 - t flip).

It saves:
- input + recon + a small xt scan (once)
- for every (strength, steps, cfg): start xt + a few intermediates + final output
- a contact sheet per (class, strength) to compare cfg/steps quickly

Usage:
  python grid_img2img_raedit.py

Edit the grids below if you want fewer/more runs.
"""

import os
import math
import itertools
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image, make_grid

from torchdiffeq import odeint

from src.stage2.raedit_teacher import RAEDiTTeacher


# -----------------------
# Paths / config
# -----------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

RAE_ROOT = Path(__file__).resolve().parent
stage1_cfg = RAE_ROOT / "configs/stage1/pretrained/DINOv2-B_256.yaml"
stage2_cfg = RAE_ROOT / "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"
stats_path = RAE_ROOT / "models/stats/dinov2/wReg_base/imagenet1k/stat.pt"
decoder_ckpt = RAE_ROOT / "models/decoders/dinov2/wReg_base/ViTXL_n08/model.pt"


# -----------------------
# Utilities
# -----------------------
def load_image(path: str, size: int = 224) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    tfm = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),  # [0,1]
        ]
    )
    return tfm(img).unsqueeze(0)


@torch.no_grad()
def decode_z_norm(teacher: RAEDiTTeacher, z_norm: torch.Tensor) -> torch.Tensor:
    z = teacher.guidance.denormalize(z_norm)
    x = teacher.decode_latent(z)
    return x.clamp(0, 1)


def dopri5_from_xt(teacher, x_t, t_scalar, t0, model, y, steps=200):
    """
    Integrate from t=t_scalar down to t=t0 using dopri5, with reverse-time convention:
    evaluate drift at (1 - t).
    """
    drift_body = teacher.transport.get_drift()
    ts = torch.linspace(t_scalar, t0, steps=steps, device=teacher.device, dtype=x_t.dtype)

    def f(s, x):
        t_vec = torch.full((x.shape[0],), s, device=teacher.device, dtype=x.dtype)
        t_for_model = 1.0 - t_vec
        v = drift_body(x, t_for_model, model, y=y)
        return v

    xs = odeint(f, x_t, ts, method="dopri5", rtol=1e-3, atol=1e-6)
    return xs


class CFGWrap(torch.nn.Module):
    """
    Efficient classifier-free guidance wrapper.
    Assumes underlying model signature: model(x, t, y=...)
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

        if self.null_class is None:
            # Try "true unconditional" if supported
            try:
                v_u = self.dit_wrap(xt, t, y=None)
                v_c = self.dit_wrap(xt, t, y=y)
                return v_u + self.cfg_scale * (v_c - v_u)
            except Exception as e:
                raise RuntimeError(
                    "Model does not accept y=None. Provide null_class that the model was trained with."
                ) from e

        # Batched unconditional+conditional
        y_null = torch.full((B,), int(self.null_class), device=y.device, dtype=y.dtype)
        xt_in = torch.cat([xt, xt], dim=0)
        t_in = torch.cat([t, t], dim=0)
        y_in = torch.cat([y_null, y], dim=0)

        v = self.dit_wrap(xt_in, t_in, y=y_in)
        v_u, v_c = v.chunk(2, dim=0)
        return v_u + self.cfg_scale * (v_c - v_u)


def run_once(
    teacher: RAEDiTTeacher,
    rgb: torch.Tensor,
    x1: torch.Tensor,
    target_class: int,
    strength: float,
    steps: int,
    cfg_scale: float,
    null_class: int,
    save_n: int,
    base_outdir: str,
    seed: int,
):
    # Deterministic-ish across runs
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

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

    # Forward/noising path: x0 -> x1 at time t
    x0 = torch.randn_like(x1)
    _, x_t, _ = teacher.transport.path_sampler.plan(t, x0, x1)

    y = torch.tensor([target_class], dtype=torch.long, device=teacher.device)

    if cfg_scale is not None and cfg_scale > 0:
        model = CFGWrap(teacher.dit_wrap, cfg_scale=cfg_scale, null_class=null_class).to(teacher.device)
    else:
        model = teacher.dit_wrap

    # Output folder name you can read quickly
    run_dir = Path(base_outdir) / f"cls{target_class}_str{strength:.2f}_stp{steps:04d}_cfg{cfg_scale:.1f}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save inputs for this run
    save_image(rgb, str(run_dir / "00_input.png"))
    save_image(decode_z_norm(teacher, x1), str(run_dir / "00_recon_x1.png"))
    save_image(decode_z_norm(teacher, x_t), str(run_dir / "01_xt_start.png"))

    xs = dopri5_from_xt(
        teacher=teacher,
        x_t=x_t,
        t_scalar=t_scalar,
        t0=t0,
        model=model,
        y=y,
        steps=steps,
    )

    # Save intermediates + final
    save_every = max(1, xs.shape[0] // max(1, save_n))
    keep = []
    for i in range(0, xs.shape[0], save_every):
        img = decode_z_norm(teacher, xs[i])
        save_image(img, str(run_dir / f"{i:04d}_step.png"))
        keep.append(img[0])
    x_final = xs[-1]
    out_img = decode_z_norm(teacher, x_final)
    save_image(out_img, str(run_dir / "99_output.png"))

    # return final image for contact sheets
    return out_img[0].detach().cpu(), str(run_dir)


def save_contact_sheet(images, labels, outpath, nrow=6):
    """
    images: list of CHW tensors in [0,1]
    labels: list of short strings
    """
    # Make a grid; labels are not drawn on-image to keep deps minimal.
    # We save a sidecar .txt with ordering.
    grid = make_grid(images, nrow=nrow, padding=8)
    save_image(grid, outpath)

    txt_path = str(Path(outpath).with_suffix(".txt"))
    with open(txt_path, "w", encoding="utf-8") as f:
        for i, lab in enumerate(labels):
            f.write(f"{i:03d}: {lab}\n")


@torch.no_grad()
def main():
    # -----------------------
    # USER SETTINGS
    # -----------------------
    image_path = "cat_2.png"

    # Choose which classes to sweep:
    # 207: golden retriever (per your note)
    # 279: arctic fox (per your note)
    classes = [207, 279]

    # Grids (edit freely)
    strengths = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    steps_list = [200, 400, 600, 800, 1000]
    cfg_scales = [0.0, 4.0, 8.0, 12.0, 16.0, 18.0, 20.0, 22.0]

    # Keep intermediate saves small (saves disk/time)
    save_n = 3

    # Null class used for unconditional (keep what you used)
    null_class = 1000

    # Repeatability
    seed = 0

    # Base output folder
    base_outdir = "sweep_img2img_raedit"
    os.makedirs(base_outdir, exist_ok=True)

    # -----------------------
    # Init teacher once
    # -----------------------
    teacher = RAEDiTTeacher(
        stage1_cfg=stage1_cfg,
        stage2_cfg=stage2_cfg,
        stats_path=stats_path,
        decoder_ckpt=decoder_ckpt,
        device=device,
    ).eval()

    # Load + encode once
    rgb = load_image(image_path, size=224).to(teacher.device)
    z = teacher.encode_image(rgb)
    x1 = teacher.guidance.normalize(z)

    # Save a small xt scan once for reference
    scan_dir = Path(base_outdir) / "scan"
    scan_dir.mkdir(parents=True, exist_ok=True)
    save_image(rgb, str(scan_dir / "00_input.png"))
    save_image(decode_z_norm(teacher, x1), str(scan_dir / "00_recon_x1.png"))

    t0, t1 = teacher.transport.check_interval(
        teacher.transport.train_eps,
        teacher.transport.sample_eps,
        sde=False,
        eval=True,
        reverse=False,
        last_step_size=0.0,
    )
    cands = [0.50, 0.65, 0.75, 0.85, 0.92, 0.96, 0.98]
    x0_scan = torch.randn_like(x1)
    for s in cands:
        t_scalar = t0 + (t1 - t0) * s
        t = torch.full((1,), t_scalar, device=teacher.device, dtype=x1.dtype)
        _, xt, _ = teacher.transport.path_sampler.plan(t, x0_scan, x1)
        save_image(decode_z_norm(teacher, xt), str(scan_dir / f"scan_xt_s={s:.2f}.png"))

    # -----------------------
    # Sweep
    # -----------------------
    print("Running sweep...")
    for cls in classes:
        class_dir = Path(base_outdir) / f"class_{cls}"
        class_dir.mkdir(parents=True, exist_ok=True)

        # For each class and strength, we also create a contact sheet of outputs across (steps,cfg)
        for strength in strengths:
            outs = []
            labels = []

            for steps, cfg in itertools.product(steps_list, cfg_scales):
                # Skip cfg=0 with CFGWrap; we treat cfg=0 as disabled
                cfg_val = float(cfg)
                out_img, run_dir = run_once(
                    teacher=teacher,
                    rgb=rgb,
                    x1=x1,
                    target_class=cls,
                    strength=float(strength),
                    steps=int(steps),
                    cfg_scale=cfg_val,
                    null_class=null_class,
                    save_n=save_n,
                    base_outdir=str(class_dir),
                    seed=seed,
                )
                outs.append(out_img)
                labels.append(f"stp{steps}-cfg{cfg_val:.1f}")

                print(f"[cls {cls}] strength={strength:.2f} steps={steps} cfg={cfg_val:.1f} -> {run_dir}")

            # Save contact sheet for quick comparison
            sheet_path = class_dir / f"CONTACT_cls{cls}_str{strength:.2f}.png"
            nrow = max(1, len(cfg_scales))
            save_contact_sheet(outs, labels, str(sheet_path), nrow=nrow)

    print("Done. Outputs in:", base_outdir)


if __name__ == "__main__":
    main()
