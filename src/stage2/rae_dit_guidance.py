# stage2/rae_dit_guidance.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn


def _to_tensor(x, device, dtype=torch.float32) -> torch.Tensor:
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(x, device=device, dtype=dtype)


@dataclass
class Stats:
    mean: torch.Tensor
    var: torch.Tensor

    @property
    def std(self) -> torch.Tensor:
        # Safe std
        return torch.sqrt(torch.clamp(self.var, min=0.0))


class RAEDiTGuidance(nn.Module):
    """
    Glue object for Stage2 DiT + Stage1 stats (+ optional decoder).

    Typical flows:
      - SDS/denoising in normalized latent space (z_norm)
      - Optionally decode to RGB via RAE decoder (expects *denormalized* latents)

    Conventions:
      - latent shape: (B, C=768, H=16, W=16)
      - stats mean/var are broadcastable to that shape (often exactly [768,16,16])
      - z_norm = (z - mean) / (std + eps)
    """

    def __init__(
        self,
        dit: nn.Module,
        stats_mean,
        stats_var,
        decoder: Optional[nn.Module] = None,
        device: Union[str, torch.device] = "cuda",
        eps: float = 1e-6,
        freeze_dit: bool = True,
        freeze_decoder: bool = True,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.eps = float(eps)
        self.dtype = dtype

        # --- DiT ---
        self.dit = dit.to(self.device).eval()
        if freeze_dit:
            for p in self.dit.parameters():
                p.requires_grad_(False)

        # --- Stats ---
        var = _to_tensor(stats_var, self.device, dtype=self.dtype)
        mean = _to_tensor(stats_mean, self.device, dtype=self.dtype)

        if var is None:
            raise ValueError("stats_var is None (need var to normalize).")

        # In your repo stat.pt has mean=None sometimes; make it explicit & safe.
        if mean is None:
            mean = torch.zeros_like(var, dtype=self.dtype, device=self.device)

        self.stats = Stats(mean=mean, var=var)

        # --- Decoder (optional) ---
        self.decoder = None
        if decoder is not None:
            self.decoder = decoder.to(self.device).eval()
            if freeze_decoder:
                for p in self.decoder.parameters():
                    p.requires_grad_(False)

    # --------------------------
    # Stats helpers
    # --------------------------
    def _broadcast_stats(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Ensure mean/var are broadcastable to z.
        Accepts:
          - (C,H,W) stats with z (B,C,H,W)
          - (1,C,H,W) stats
          - (B,C,H,W) stats
        """
        mean, var = self.stats.mean, self.stats.var
        if mean.dim() == 3:
            mean = mean.unsqueeze(0)
        if var.dim() == 3:
            var = var.unsqueeze(0)

        # If z has batch dimension but stats are [1,...], broadcasting works.
        # If stats accidentally on CPU/different dtype, fix:
        mean = mean.to(device=z.device, dtype=z.dtype)
        var = var.to(device=z.device, dtype=z.dtype)
        return mean, var

    def normalize(self, z: torch.Tensor) -> torch.Tensor:
        """z (decoder space) -> z_norm (normalized space)."""
        mean, var = self._broadcast_stats(z)
        std = torch.sqrt(torch.clamp(var, min=0.0))
        return (z - mean) / (std + self.eps)

    def denormalize(self, z_norm: torch.Tensor) -> torch.Tensor:
        """z_norm -> z (decoder space)."""
        mean, var = self._broadcast_stats(z_norm)
        std = torch.sqrt(torch.clamp(var, min=0.0))
        return z_norm * (std + self.eps) + mean

    # --------------------------
    # DiT forward
    # --------------------------
    @torch.no_grad()
    def predict_velocity(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        class_id: torch.Tensor,
    ) -> torch.Tensor:
        """
        Returns v_hat in the same shape as z_t: (B,768,16,16).
        Handles both forward signatures:
          - dit(z, t, y)
          - dit(z, t, cond=y)
        """
        # normalize types/devices
        z_t = z_t.to(self.device)
        t = t.to(self.device)
        class_id = class_id.to(self.device)

        try:
            return self.dit(z_t, t, class_id)
        except TypeError:
            return self.dit(z_t, t, cond=class_id)

    # --------------------------
    # Decode
    # --------------------------
    @torch.no_grad()
    def decode(self, z_norm: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        """
        Decode normalized latents -> RGB.
        This assumes self.decoder exists and expects *denormalized* latents.
        """
        if self.decoder is None:
            raise RuntimeError("No decoder was provided to RAEDiTGuidance.")
        z = self.denormalize(z_norm)
        x = self.decoder(z)

        # some decoders output in [-1,1], some in [0,1] — we handle safely
        if clamp:
            x = x.clamp(0.0, 1.0)
        return x


# import by using - from stage2.rae_dit_guidance import RAEDiTGuidance
# DINOv2 Encoder  →  z (768×16×16)
#       ↓ normalize (with stats)
# DiT (Stage 2)   →  predict v_hat (velocity)
#       ↓ integrate / SDS loss
# RAE Decoder     →  reconstruct image
