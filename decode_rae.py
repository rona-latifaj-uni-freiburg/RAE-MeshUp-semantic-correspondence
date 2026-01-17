# decode_rae.py
# Use the official RAE Stage-1 sample script to decode tokens -> image.
# It creates a tiny override YAML with your local ckpt/stat paths and calls src/stage1_sample.py.
#
# Usage:
#   python decode_rae.py --image cat.jpg --out out.png
# Optional:
#   --decoder models/decoders/dinov2/wReg_base/ViTXL_n08/model.pt
#   --stats   models/stats/dinov2/wReg_base/imagenet1k/stat.pt
#   --size    256

import argparse, subprocess, sys, tempfile
from pathlib import Path
import textwrap

# Defaults from your setup
DEFAULT_DECODER = "models/decoders/dinov2/wReg_base/ViTXL_n08/model.pt"
DEFAULT_STATS   = "models/stats/dinov2/wReg_base/imagenet1k/stat.pt"
DEFAULT_SIZE    = 256

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Input RGB image (any natural image is fine).")
    ap.add_argument("--out",   default="out.png", help="Output reconstruction path.")
    ap.add_argument("--decoder", default=DEFAULT_DECODER)
    ap.add_argument("--stats",   default=DEFAULT_STATS)
    ap.add_argument("--size",    type=int, default=DEFAULT_SIZE, help="Recon image size (256 or 512, must match decoder).")
    args = ap.parse_args()

    repo_root = Path(__file__).parent.resolve()
    stage1_sample = repo_root / "src" / "stage1_sample.py"
    if not stage1_sample.exists():
        print(f"Missing file: {stage1_sample}. Make sure you cloned the RAE repo here.", file=sys.stderr)
        sys.exit(1)

    # We point to a pretrained Stage-1 config and override ckpt/stat + image path.
    # The README notes pretrained Stage-1 configs live under configs/stage1/pretrained/.
    # We'll reference a DINOv2-B + Decoder-XL 256 config and override paths.
    # If your repo uses a slightly different filename, adjust "config_path" below.
    config_path = repo_root / "configs" / "stage1" / "pretrained" / "DINOv2-B_decXL_256.yaml"
    if not config_path.exists():
        # Fallback: try a generic name; otherwise, ask user to set the exact path.
        print("Could not find configs/stage1/pretrained/DINOv2-B_decXL_256.yaml", file=sys.stderr)
        print("Please locate the correct Stage-1 pretrained config under configs/stage1/pretrained/ and update 'config_path' in decode_rae.py.", file=sys.stderr)
        sys.exit(1)

    # Create a tiny OmegaConf override file that sets the ckpt/stat and IO.
    # The repo’s config schema (README) includes:
    #   stage_1.ckpt : path to decoder checkpoint
    #   misc.latent_size : [768,16,16]
    #   (The sample script reads --image and writes an output PNG.)
    override_text = textwrap.dedent(f"""
    stage_1:
      ckpt: {str(Path(args.decoder).resolve())}
    misc:
      latent_size: [768, 16, 16]
    io:
      image: {str(Path(args.image).resolve())}
      save_path: {str(Path(args.out).resolve())}
      image_size: {args.size}
    stats:
      path: {str(Path(args.stats).resolve())}
    """).strip()+"\n"

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(override_text)

    # Run the official sample script with base config + our override
    # Most Hydra/OmegaConf setups accept many "-c key=value" overrides,
    # but here we supply a small file via `--config` twice (base + override).
    # If the script expects a single --config, many repos accept a comma-list or multi flags.
    # We'll try: --config <base> --config <override>. If your script only accepts one,
    # you can add "defaults" includes into the override file instead.
    cmd = [
        sys.executable, str(stage1_sample),
        "--config", str(config_path),
        "--config", str(tmp_path),
    ]
    print("Running:", " ".join(cmd))
    try:
        subprocess.check_call(cmd, cwd=str(repo_root))
    except subprocess.CalledProcessError as e:
        print("\nStage-1 sample failed. If it complains about multiple --config flags,")
        print("merge the override into the base YAML manually:")
        print(f"  base:    {config_path}")
        print(f"  override:{tmp_path}")
        print("and run:")
        print(f"  python src/stage1_sample.py --config {config_path}")
        sys.exit(e.returncode)
    finally:
        pass  # keep tmp override for inspection

    print(f"\nSaved reconstruction to: {args.out}")

if __name__ == "__main__":
    main()
