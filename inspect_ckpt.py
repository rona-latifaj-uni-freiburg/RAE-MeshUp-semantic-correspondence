# save as inspect_ckpt.py and run with the same env
import re, torch, sys
ckpt_path = sys.argv[1]
ckpt = torch.load(ckpt_path, map_location="cpu")
sd = None
for k in ["state_dict","model","ema","ema_state_dict"]:
    if isinstance(ckpt, dict) and k in ckpt and isinstance(ckpt[k], dict):
        sd = ckpt[k]; break
if sd is None: sd = ckpt if isinstance(ckpt, dict) else ckpt.state_dict()

def shape(k): return tuple(sd[k].shape) if k in sd else None

# d_model via qkv
qkv_key = next((k for k in sd if k.endswith("attn.qkv.weight")), None)
d_model = shape(qkv_key)[1] if qkv_key else None

# depth via highest blocks.N.*
block_ids = []
for k in sd:
    m = re.search(r"blocks\.(\d+)\.", k)
    if m: block_ids.append(int(m.group(1)))
depth = (max(block_ids)+1) if block_ids else None

# classes via y_embedder
num_classes = None
for k in ["y_embedder.embedding_table.weight", "label_emb.weight"]:
    if k in sd:
        num_classes = shape(k)[0]

has_s_proj = any(k.startswith("s_projector.") for k in sd)

print("d_model:", d_model)
print("depth:", depth)
print("num_classes (table rows):", num_classes)
print("has s_projector:", has_s_proj)
