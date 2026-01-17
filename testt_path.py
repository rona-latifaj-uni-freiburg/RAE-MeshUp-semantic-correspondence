import torch

xt = torch.randn(1,768,16,16, device=teacher.device)
t  = torch.tensor([0.5], device=teacher.device, dtype=xt.dtype)
y  = torch.tensor([207], device=teacher.device, dtype=torch.long)

# try conditional
_ = teacher.dit_wrap(xt, t, y=y)

# try unconditional variants
for kwargs in [{"y": None}, {"cond": None}, {}, {"y": torch.tensor([1000], device=teacher.device)}]:
    try:
        out = teacher.dit_wrap(xt, t, **kwargs)
        print("uncond ok with:", kwargs, "out mean", out.abs().mean().item())
    except Exception as e:
        print("uncond FAIL with:", kwargs, "->", type(e).__name__, e)
