# test_dit_forward.py
# Usage:
#   python test_dit_forward.py --config <path/to/stage2_config.yaml> \
#     --ckpt models/DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-S_ep14/stage2_model.pt \
#     --class_id 281 --t 50 --device cuda

import argparse, sys, os
from pathlib import Path
import torch

# Make sure repo's src/ is importable if not already
repo_root = Path(__file__).parent.resolve()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from omegaconf import OmegaConf
from src.utils.model_utils import instantiate_from_config

def load_model_from_config(cfg_path: Path):
    cfg = OmegaConf.load(str(cfg_path))
    # Try common nesting keys for stage-2
    for key in ["stage_2", "model", "dit", "stage2", "network"]:
        if key in cfg:
            model_cfg = cfg[key]
            break
    else:
        # If the top-level *is* the model config
        model_cfg = cfg
    model = instantiate_from_config(model_cfg)
    return model

def smart_load_state_dict(model, ckpt_path: Path):
    ckpt = torch.load(str(ckpt_path), map_location="cpu")

    # choose a sub-dict if present
    candidates = []
    if isinstance(ckpt, dict):
        for k in ["state_dict", "model", "ema", "ema_state_dict"]:
            if k in ckpt and isinstance(ckpt[k], dict):
                candidates.append((k, ckpt[k]))
    if not candidates:
        candidates.append(("raw", ckpt if isinstance(ckpt, dict) else ckpt.state_dict()))

    model_sd = model.state_dict()
    best_name, best_sd, best_hits = None, None, -1

    # pick the candidate with most matching shapes
    for name, sd in candidates:
        hits = 0
        for k, v in sd.items():
            if k in model_sd and tuple(v.shape) == tuple(model_sd[k].shape):
                hits += 1
        if hits > best_hits:
            best_name, best_sd, best_hits = name, sd, hits

    print(f"Selected sub-dict: {best_name} with {best_hits} matching tensors")

    # filter by exact shape
    filtered = {k: v for k, v in best_sd.items()
                if k in model_sd and tuple(v.shape) == tuple(model_sd[k].shape)}

    missing_keys = [k for k in model_sd.keys() if k not in filtered]
    unexpected_keys = [k for k in best_sd.keys() if k not in model_sd]

    model.load_state_dict(filtered, strict=False)
    print(f"Loaded (filtered) with strict=False")
    print(f"  kept {len(filtered)} tensors")
    print(f"  missing in ckpt or mismatched shape: {len(missing_keys)} (e.g., {missing_keys[:8]})")
    print(f"  unexpected in ckpt: {len(unexpected_keys)} (e.g., {unexpected_keys[:8]})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--class_id", type=int, default=281)  # tabby cat
    ap.add_argument("--t", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")

    print("Loading model from:", args.config)
    model = load_model_from_config(args.config)
    model.eval().to(device)

    print("Loading weights from:", args.ckpt)
    smart_load_state_dict(model, args.ckpt)

    # Dummy latent + timestep + class id
    B, C, H, W = 1, 768, 16, 16
    z_t = torch.randn(B, C, H, W, device=device)
    t = torch.tensor([args.t], dtype=torch.long, device=device)
    y = torch.tensor([args.class_id], dtype=torch.long, device=device)

    # Try common forward signatures: (z, t, y) or (z, t, cond=y)
    with torch.no_grad():
        try:
            v_hat = model(z_t, t, y)
        except TypeError:
            v_hat = model(z_t, t, cond=y)

    print("v_hat shape:", tuple(v_hat.shape))  # expect (1, 768, 16, 16)

if __name__ == "__main__":
    main()
