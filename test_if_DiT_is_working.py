import torch
ckpt = torch.load("models/DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-S_ep14/stage2_model.pt", map_location="cpu")

# Inspect top-level keys
print(list(ckpt.keys())[:10])
print(ckpt['pos_embed'].shape)  # should be (1,256,384) for DiT-S

# If the repo has a model class, e.g. src/stage2/dit.py
from stage2.dit import DiTModel
model = DiTModel(...)
model.load_state_dict(ckpt)
model.eval()
z = torch.randn(1,768,16,16)
t = torch.tensor([50])
y = torch.tensor([281])  # e.g. tabby cat class
out = model(z, t, y)
print(out.shape)
