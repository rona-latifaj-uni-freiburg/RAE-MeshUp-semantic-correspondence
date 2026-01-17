import torch
from pathlib import Path

root = Path("models")

paths = {
    "latent_stats": root / "stats/dinov2/wReg_base/imagenet1k/stat.pt",
    "decoder": root / "decoders/dinov2/wReg_base/ViTXL_n08/model.pt",
    "dit_stage2": root / "DiTs/Dinov2/wReg_base/ImageNet256/DiTDH-S_ep14/stage2_model.pt",
}

print("\n🔍 Checking RAE–DiT model files...\n")

for name, path in paths.items():
    if not path.exists():
        print(f"❌ Missing: {name} ({path})")
        continue
    print(f"✅ Found {name}: {path}")
    try:
        data = torch.load(path, map_location="cpu")
        # Show top-level structure
        if isinstance(data, dict):
            keys = list(data.keys())
            print(f"   └─ Loaded OK, top-level keys: {keys[:5]}")
            # Print shape of first tensor to be sure weights look right
            first_tensor = None
            for k, v in data.items():
                if torch.is_tensor(v):
                    first_tensor = v
                    break
            if first_tensor is not None:
                print(f"   └─ Example tensor {k}: {tuple(first_tensor.shape)}")
        else:
            print(f"   └─ Loaded object type: {type(data)}")
    except Exception as e:
        print(f"   ⚠️ Could not load: {e}")

print("\n✅ Check complete.\n")
