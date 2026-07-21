from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import argparse, numpy as np, torch
from vb_agent.config import Config
from vb_agent.data import load_batch
from vb_agent.model import EfficientMLLM  # teacher (fallback)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--pid", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pet_only", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    cfg = Config()
    cfg.data_root = args.data_root

    batch = load_batch(cfg, [args.pid], pet_only=args.pet_only)

    # Load model class used by train_infer/build_index in this repo by importing from vb_agent.model_pet_only if present.
    model = None
    try:
        from vb_agent.pet_student import VBPETStudent
        model = VBPETStudent(cfg)
        forward = lambda b: model(b, pet_only=True, return_evidence=True)
    except Exception:
        # fallback to multimodal model but in pet_only mode
        model = EfficientMLLM(cfg)
        forward = lambda b: model(b, pet_only=True, return_evidence=True)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("Loaded ckpt. missing_keys:", len(missing), "unexpected_keys:", len(unexpected))
    model.eval()

    with torch.no_grad():
        out = forward(batch)
    tile = out.get("tile_heat_raw", out.get("tile_heat", None))
    if tile is not None:
        tile = tile.detach().cpu().numpy().reshape(-1)
        print("tile_heat (raw) min/max:", float(tile.min()), float(tile.max()), "vals:", tile)
    z = out.get("z_hot", None)
    if z is not None:
        z = z.detach().cpu().numpy().reshape(-1)
        print("z_hot norm:", float(np.linalg.norm(z)), "head:", z[:10])

if __name__ == "__main__":
    main()
