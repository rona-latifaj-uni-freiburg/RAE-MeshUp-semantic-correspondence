# src/stage2/raedit_teacher.py

from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from src.utils.model_utils import instantiate_from_config
from stage2.rae_dit_guidance import RAEDiTGuidance

from src.stage2.transport.transport import Transport, ModelType, PathType, WeightType


class RAEDiTTeacher(nn.Module):
    """
    Thin wrapper around:
      - Stage-1 RAE (DINOv2-B encoder + ViTXL decoder)
      - Stage-2 DiT (DiTDH-XL)
      - RAEDiTGuidance (for velocity prediction)

    This is the object you will plug into MeshUp instead of Stable Diffusion.
    """

    def __init__(
        self,
        stage1_cfg: Path,
        stage2_cfg: Path,
        stats_path: Path,
        decoder_ckpt: Path,
        device: str = "cuda",
    ):
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        stage1_cfg = Path(stage1_cfg)
        stage2_cfg = Path(stage2_cfg)
        stats_path = Path(stats_path)
        decoder_ckpt = Path(decoder_ckpt)

        # ---------- 1) Load Stage-1 RAE (encoder + decoder + stats) ----------
        s1_cfg = OmegaConf.load(str(stage1_cfg))
        # config key is "stage_1" in DINOv2-B_256.yaml
        rae_cfg = s1_cfg["stage_1"]

        # Make sure it uses your downloaded decoder + stats
        rae_cfg.params.pretrained_decoder_path = str(decoder_ckpt)
        rae_cfg.params.normalization_stat_path = str(stats_path)

        self.rae = instantiate_from_config(rae_cfg).to(self.device)
        self.rae.eval()

        # Try to fetch stats from the loaded RAE (if it exposes them)
        # Otherwise, load directly from file:
        mean, var = self._load_stats_from_file(stats_path)

        # ---------- 2) Load Stage-2 DiT (DiTDH-XL) ----------
        s2_cfg = OmegaConf.load(str(stage2_cfg))
        dit_cfg = s2_cfg["stage_2"]  # in DiTDHXL-DINOv2-B.yaml

        self.dit = instantiate_from_config(dit_cfg).to(self.device)
        self.dit.eval()

        for p in self.dit.parameters():
            p.requires_grad_(False)

        # ✅ wrap AFTER self.dit exists
        self.dit_wrap = _DiTWrap(self.dit)

        tp = s2_cfg["transport"]["params"]
        import math
        time_dist_shift = math.sqrt(
            float(s2_cfg["misc"]["time_dist_shift_dim"]) / float(s2_cfg["misc"]["time_dist_shift_base"])
        )

        self.transport = Transport(
            model_type=ModelType.VELOCITY,
            path_type=PathType[tp["path_type"].upper()],
            loss_type=WeightType.NONE,
            time_dist_type=tp["time_dist_type"],
            time_dist_shift=time_dist_shift,
            train_eps=1e-3,
            sample_eps=1e-3,
        )
        print("time_dist_shift =", time_dist_shift, "time_dist_type =", tp["time_dist_type"])


        # NOTE: this config already has the correct ckpt entry:
        #   ckpt: models/DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-XL/stage2_model.pt
        # so instantiate_from_config will load weights for you.
        self.dit = instantiate_from_config(dit_cfg).to(self.device)
        self.dit.eval()

        # ---------- 3) Wrap everything in RAEDiTGuidance ----------
        # Here we pass the *decoder* module used by RAE (already loaded with ckpt)
        decoder = self.rae.decoder
        self.guidance = RAEDiTGuidance(
            self.dit,
            mean,
            var,
            decoder,
            device=str(self.device),
        )

    # ------------------------------------------------------------------
    # Helper: load stats (mean / var) for latents
    # ------------------------------------------------------------------
    @staticmethod
    def _load_stats_from_file(stats_path: Path) -> Tuple[torch.Tensor, torch.Tensor]:
        d = torch.load(str(stats_path), map_location="cpu")
        if not (isinstance(d, dict) and "mean" in d and "var" in d):
            raise ValueError(f"stat file {stats_path} missing mean/var keys")

        mean, var = d["mean"], d["var"]

        # var must be a tensor
        if not torch.is_tensor(var):
            var = torch.as_tensor(var, dtype=torch.float32)

        # mean in your file was None → default to zeros with same shape as var
        if mean is None:
            mean = torch.zeros_like(var, dtype=torch.float32)
        elif not torch.is_tensor(mean):
            mean = torch.as_tensor(mean, dtype=torch.float32)

        return mean, var

    # ------------------------------------------------------------------
    #  API: encode / decode
    # ------------------------------------------------------------------
    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode an image to latent tokens.

        Args:
            x: [B,3,H,W] tensor, already preprocessed to match DINOv2-B_256
               (e.g. resized to 224, normalized like in stage1_sample.py)

        Returns:
            z: [B,768,16,16] latent tensor
        """
        x = x.to(self.device)

        # Depending on how RAE is implemented, you might have:
        #   z = self.rae.encode(x)                # if it defines encode()
        # or:
        #   out = self.rae(x); z = out["z"]       # if it returns a dict
        # Below is the common pattern in these repos; adjust if needed.
        if hasattr(self.rae, "encode"):
            z = self.rae.encode(x)
        else:
            out = self.rae(x)
            # try a couple of common keys:
            for key in ["z", "latent", "latents"]:
                if isinstance(out, dict) and key in out:
                    z = out[key]
                    break
            else:
                raise RuntimeError("Could not find latent in RAE output")
        return z

    @torch.no_grad()
    def decode_latent(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latents back to images.

        Args:
            z: [B,768,16,16]

        Returns:
            x_rec: [B,3,256,256] or similar
        """
        z = z.to(self.device)

        if hasattr(self.rae, "decode"):
            x_rec = self.rae.decode(z)
        else:
            # In RAE, there's usually a dedicated decoder module
            if not hasattr(self.rae, "decoder"):
                raise RuntimeError("RAE has no .decode() or .decoder attribute")
            x_rec = self.rae.decoder(z)

        return x_rec

    # ------------------------------------------------------------------
    #  API: DiT velocity prediction (for SDS)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def predict_velocity(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        class_id: torch.Tensor,
    ) -> torch.Tensor:
        """
        Wrapper around RAEDiTGuidance:

        Args:
            z_t:      [B,768,16,16] noisy latent
            t:        [B] integer timesteps
            class_id: [B] ImageNet class IDs

        Returns:
            v_hat: [B,768,16,16]
        """
        z_t = z_t.to(self.device)
        t = t.to(self.device)
        class_id = class_id.to(self.device)
        return self.guidance.predict_velocity(z_t, t, class_id)

    @torch.no_grad()
    def encode_image_to_norm_latent(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode_image(x)                 # z in “decoder space”
        z_norm = self.guidance.normalize(z)      # normalize using mean/var
        return z_norm

    @torch.no_grad()
    def decode_norm_latent(self, z_norm: torch.Tensor) -> torch.Tensor:
        return self.guidance.decode(z_norm)      # denorm + decoder + clamp

    def SDS(self, rgb: torch.Tensor, class_id: torch.Tensor) -> dict:
        rgb = rgb.to(self.device)
        class_id = class_id.to(self.device)

        z = self.encode_image(rgb)
        z_norm = self.guidance.normalize(z)

        terms = self.transport.training_losses(self.dit_wrap, z_norm, model_kwargs={"y": class_id})
        loss_sds = terms["loss"].mean()

        grad = torch.autograd.grad(loss_sds, rgb, retain_graph=True, create_graph=False)[0]
        grad = torch.nan_to_num(grad)

        return {"loss_sds": loss_sds, "grad_norm": grad.norm().detach(), "grad": grad.detach()}

    
class _DiTWrap(nn.Module):
    def __init__(self, dit: nn.Module):
        super().__init__()
        self.dit = dit

    def forward(self, xt, t, y=None, cond=None):
        cls = y if y is not None else cond
        return self.dit(xt, t, cls)
