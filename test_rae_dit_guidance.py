# test_rae_dit_guidance.py
import torch
from pathlib import Path
from omegaconf import OmegaConf
from src.utils.model_utils import instantiate_from_config
from stage2.rae_dit_guidance import RAEDiTGuidance

RAE_ROOT = Path(__file__).resolve().parent
config_path  = RAE_ROOT / "configs/stage2/sampling/ImageNet256/DiTDHXL-DINOv2-B.yaml"
ckpt_path    = RAE_ROOT / "models/DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt"
stats_path   = RAE_ROOT / "models/stats/dinov2/wReg_base/imagenet1k/stat.pt"
decoder_path = RAE_ROOT / "models/decoders/dinov2/wReg_base/ViTXL_n08/model.pt"
device = "cuda" if torch.cuda.is_available() else "cpu"

def load_dit(cfg_path: Path, device: str):
    cfg = OmegaConf.load(str(cfg_path))
    # in this config, the stage_2 section already has `ckpt: ...DiTDH-XL...`
    dit_cfg = cfg["stage_2"]
    model = instantiate_from_config(dit_cfg).to(device)
    model.eval()
    return model

def load_stats(stats_path: Path, device: str):
    d = torch.load(str(stats_path), map_location="cpu")
    assert isinstance(d, dict) and "mean" in d and "var" in d, "stat.pt missing mean/var"

    mean, var = d["mean"], d["var"]

    # var must be a tensor
    if not torch.is_tensor(var):
        var = torch.as_tensor(var, dtype=torch.float32)

    # mean is None in your file → use zeros with same shape
    if mean is None:
        print("ℹ️ stats.mean is None → using zeros with same shape as var.")
        mean = torch.zeros_like(var, dtype=torch.float32)
    elif not torch.is_tensor(mean):
        mean = torch.as_tensor(mean, dtype=torch.float32)

    return mean.to(device, torch.float32), var.to(device, torch.float32)

def load_decoder(decoder_path: Path, device: str):
    dec_cfg = OmegaConf.create({
        "target": "stage1.decoders.decoder.GeneralDecoder",
        "params": {"config_path": "configs/decoder/ViTXL"}
    })
    decoder = instantiate_from_config(dec_cfg).to(device)
    sd = torch.load(str(decoder_path), map_location="cpu")
    decoder.load_state_dict(sd, strict=False)
    decoder.eval()
    return decoder

def load_decoder_via_stage1(stage1_cfg_path: Path, decoder_path: Path, stats_path: Path, device: str):
    cfg = OmegaConf.load(str(stage1_cfg_path))
    cfg.stage_1.params.pretrained_decoder_path = str(decoder_path)
    cfg.stage_1.params.normalization_stat_path = str(stats_path)
    rae = instantiate_from_config(cfg["stage_1"]).to(device)
    rae.eval()
    return rae.decoder

if __name__ == "__main__":
    dit = load_dit(config_path, device)
    mean, var = load_stats(stats_path, device)

    stage1_cfg = RAE_ROOT / "configs/stage1/pretrained/DINOv2-B_256.yaml"
    decoder = load_decoder_via_stage1(stage1_cfg, decoder_path, stats_path, device)

    guidance = RAEDiTGuidance(dit, mean, var, decoder, device=device)

    z_t = torch.randn(1, 768, 16, 16, device=device)
    t = torch.tensor([50], dtype=torch.long, device=device)
    class_id = torch.tensor([281], dtype=torch.long, device=device)

    with torch.no_grad():
        v_hat = guidance.predict_velocity(z_t, t, class_id)

    print("✅ v_hat shape:", tuple(v_hat.shape))
