# encode_dinov2.py
# Frozen DINOv2-B/14 encoder → 16x16x768 tokens (normalized with RAE stats)
# Usage:
#   python encode_dinov2.py path/to/image.jpg
# Expected:
#   debug input shape to DINOv2: (1, 3, 224, 224)
#   debug stats: torch.Size([768, 16, 16]) torch.Size([768, 16, 16])
#   Tokens: torch.Size([1, 768, 16, 16]) torch.float32 cuda:0

import sys
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np

# ---------- Config ----------
IMG_SIZE = 224          # must be divisible by patch size 14 → 224 = 16*14
TOKENS_HW = 16          # grid size expected by your stats/decoder
TOKEN_DIM = 768         # DINOv2-B channels
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Anchor stats path to this file's directory so it works no matter where you run from
STATS_PATH = Path(__file__).parent / "models/stats/dinov2/wReg_base/imagenet1k/stat.pt"

# ---------- Preprocess: force exact 224x224 ----------
preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.485, 0.456, 0.406),
                         std=(0.229, 0.224, 0.225)),
])

def load_dinov2_frozen():
    """
    Load DINOv2 Base/14 (regularized) via torch.hub and freeze it.
    This will download weights on first use and cache them afterwards.
    """
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')
    model.eval().requires_grad_(False)
    return model.to(DEVICE)

def _grid_from_patch_tokens(patch_tokens: torch.Tensor) -> torch.Tensor:
    """
    patch_tokens: [B, N, C]
    returns grid: [B, C, TOKENS_HW, TOKENS_HW] (upsampled/interpolated if needed)
    """
    B, N, C = patch_tokens.shape
    assert C == TOKEN_DIM, f"Expected token dim {TOKEN_DIM}, got {C}"
    # try to infer square grid
    H = W = int(round(N ** 0.5))
    if H * W != N:
        # fallback: assume near-square and pad/trim; but for vitb14 with 224, N==16*16
        H = W = int(np.sqrt(N))
    grid = patch_tokens.transpose(1, 2).reshape(B, C, H, W)  # [B,C,H,W]
    if (H, W) != (TOKENS_HW, TOKENS_HW):
        grid = F.interpolate(grid, size=(TOKENS_HW, TOKENS_HW), mode='bicubic', align_corners=False)
    return grid

def load_stats(path: Path, device: str):
    """
    Strict, simple loader: expects a .pt dict with keys 'mean' and/or 'var'.
    Falls back to mean=zeros if mean is missing/None. Accepts [C] or [C,H,W].
    """
    if not path.exists():
        alt = path.with_suffix(".npz")
        if not alt.exists():
            raise FileNotFoundError(f"Stats file not found: {path} (or {alt})")
        import numpy as np
        npz = np.load(str(alt))
        mean = npz.get("mean", npz.get("mu", None))
        var  = npz.get("var",  None)
        if var is None and "std" in npz:
            var = npz["std"] ** 2
    else:
        obj = torch.load(str(path), map_location="cpu")
        if not isinstance(obj, dict):
            raise TypeError(f"Expected dict in {path}, got {type(obj)}")
        mean = obj.get("mean", None)
        var  = obj.get("var",  None)
        # some dumps store std instead of var
        if var is None and "std" in obj:
            std = obj["std"]
            var = std ** 2 if isinstance(std, torch.Tensor) else (torch.tensor(std) ** 2)

    if var is None:
        raise KeyError(f"'var' missing in stats file {path}")

    # coerce to tensors
    var = torch.as_tensor(var, dtype=torch.float32)
    # if mean is missing or None, default to zeros of same shape as var
    if mean is None:
        mean = torch.zeros_like(var)
    else:
        mean = torch.as_tensor(mean, dtype=torch.float32)
        # expand mean to [C,H,W] if necessary
        if mean.ndim == 1:
            mean = mean[:, None, None]

    # ensure var is [C,H,W]
    if var.ndim == 1:
        var = var[:, None, None]

    # sanity checks
    if mean.shape != var.shape:
        raise ValueError(f"mean/var shape mismatch: {mean.shape} vs {var.shape}")

    # move to device
    mean = mean.to(device)
    var  = var.to(device)
    return mean, var

@torch.no_grad()
def encode_image_to_tokens(model, img: Image.Image) -> torch.Tensor:
    """
    Returns normalized tokens as [B, 768, 16, 16]
    """
    x = preprocess(img).unsqueeze(0).to(DEVICE)  # [1,3,224,224]
    assert x.shape[-2:] == (224, 224), f"Got {x.shape[-2:]}"
    print("debug input shape to DINOv2:", tuple(x.shape))

    # Forward to get patch tokens (exclude CLS). TorchHub DINOv2 exposes forward_features.
    feats = model.forward_features(x)

    # Common DINOv2 dict key for patch tokens:
    if isinstance(feats, dict) and 'x_norm_patchtokens' in feats:
        patch_tokens = feats['x_norm_patchtokens']  # [B, N, C]
    elif isinstance(feats, dict) and 'x_norm' in feats:
        patch_tokens = feats['x_norm']              # sometimes already patch tokens
    elif isinstance(feats, (tuple, list)):
        patch_tokens = feats[0]
    else:
        # fallback: assume it's already [B,N,C]
        patch_tokens = feats

    grid = _grid_from_patch_tokens(patch_tokens)   # [B,C,H,W] -> [B,768,16,16] after resize if needed

    # Load stats and normalize
    mean, var = load_stats(STATS_PATH, DEVICE)
    print("debug stats:", mean.shape, var.shape, mean.dtype, var.dtype)  # expect [768,16,16] float32
    print("debug stats:", mean.shape, var.shape)
    z = (grid - mean) / (var.add(1e-6).sqrt())     # [B,768,16,16]
    return z

def main():
    if len(sys.argv) < 2:
        print("Usage: python encode_dinov2.py <image_path>")
        sys.exit(1)
    img_path = Path(sys.argv[1])
    if not img_path.exists():
        print(f"Image not found: {img_path}")
        sys.exit(1)

    img = Image.open(img_path).convert("RGB")
    model = load_dinov2_frozen()
    z = encode_image_to_tokens(model, img)
    print("Tokens:", z.shape, z.dtype, z.device)

if __name__ == "__main__":
    main()
