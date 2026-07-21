import os, re, json, argparse
import numpy as np
import pandas as pd
from vb_agent.io_utils import read_csv_robust
from pathlib import Path
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from matplotlib import colors as mcolors

# ---------- Canonicalize patient IDs ----------
def _canon_pid(s: str) -> str:
    s = str(s)
    m = re.findall(r"\d+", s)
    if not m:
        return s
    return m[-1].zfill(3)

def _find_patient_nii(nii_folder: Path, canon_pid: str):
    cands = sorted(nii_folder.glob(f"*{canon_pid}*.nii*"))
    return cands[0] if cands else None

def _safe_json_load(x):
    if isinstance(x, (list, dict)):
        return x
    if pd.isna(x):
        return None
    s = str(x)
    try:
        return json.loads(s)
    except Exception:
        return None

def _tuple_zyx(coord):
    # coord could be [z,y,x] or "(z,y,x)" etc.
    if isinstance(coord, (list, tuple, np.ndarray)) and len(coord) >= 3:
        return (int(coord[0]), int(coord[1]), int(coord[2]))
    s = str(coord).strip().replace("(", "").replace(")", "")
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if len(parts) >= 3:
        return (int(float(parts[0])), int(float(parts[1])), int(float(parts[2])))
    raise ValueError(f"Bad coord: {coord}")

# ---- Subtype mapping (from your VB code) ----
SUBTYPE_ID2NAME = {
    0: "Tumour Suppression",
    1: "Tumour Instability",
    2: "Tumour Aggressiveness",
}
SUBTYPE_COLORS = {
    "Tumour Suppression": "#2ecc40",
    "Tumour Instability": "#0074d9",
    "Tumour Aggressiveness": "#ff851b",
    "unknown": "#aaaaaa",
}

def plot_pet_only_hotspots_from_csv(
    pred_csv: str,
    nii_folder: str,
    out_dir: str,
    top_k: int = 3,
    tile_size: int = 5,
    lesion_threshold: float = 0.05,
    mask_percentile=None,        # if not None, overrides lesion_threshold rule
    lesion_filter_mode: str = "any",  # any | center | frac
    min_frac: float = 0.10,
    debug: bool = True
):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = read_csv_robust(pred_csv)
    if "pid" not in df.columns:
        raise ValueError("CSV must contain column 'pid'")
    if "pet_coords_zyx" not in df.columns or "heat_tiles" not in df.columns:
        raise ValueError("CSV must contain 'pet_coords_zyx' and 'heat_tiles'")
    if "top3_pet_tiles" not in df.columns:
        raise ValueError("CSV must contain 'top3_pet_tiles' (for subtype painting)")

    nii_folder = Path(nii_folder)

    for _, row in df.iterrows():
        pid_raw = row["pid"]
        cpid = _canon_pid(pid_raw)

        nii_path = _find_patient_nii(nii_folder, cpid)
        if nii_path is None:
            print(f"❌ Missing NIfTI for {pid_raw} (canon {cpid}) in {nii_folder}")
            continue

        vol = nib.load(str(nii_path)).get_fdata()
        Z, Y, X = vol.shape

        # Build lesion mask
        if mask_percentile is not None:
            thr = float(np.percentile(vol[np.isfinite(vol)], float(mask_percentile)))
        else:
            thr = float(lesion_threshold) * float(np.nanmax(vol))
        mask = vol > thr
        if not np.any(mask):
            print(f"⚠️ [{pid_raw}] No lesion voxels above threshold; skipping.")
            continue
        lesion_coords = np.argwhere(mask)

        # Parse coords + heats
        coords_list = _safe_json_load(row["pet_coords_zyx"])
        heats = _safe_json_load(row["heat_tiles"])
        if not coords_list or heats is None:
            print(f"⚠️ [{pid_raw}] Missing coords/heats; skipping.")
            continue
        coords = [ _tuple_zyx(c) for c in coords_list ]
        heats = np.asarray(heats, dtype=float)
        if len(coords) != len(heats):
            print(f"⚠️ [{pid_raw}] coords/heats length mismatch ({len(coords)} vs {len(heats)}); skipping.")
            continue

        # Choose top-K hotspot tiles
        top_idx = np.argsort(heats)[::-1][:max(1, int(top_k))]
        top_tiles = [(coords[i], float(heats[i])) for i in top_idx]

        # Subtype map from top3_pet_tiles: coord -> (name, probs, conf)
        top3 = _safe_json_load(row["top3_pet_tiles"]) or []
        subtype_by_coord = {}
        for t in top3:
            try:
                c = _tuple_zyx(t["center_zyx"])
                sub = t.get("subtype", None)
                if sub is None:
                    continue
                lab_id = int(sub.get("label", -1))
                lab_name = SUBTYPE_ID2NAME.get(lab_id, "unknown")
                conf = float(sub.get("conf", 0.0))
                probs = sub.get("probs", None)
                subtype_by_coord[c] = (lab_name, conf, probs)
            except Exception:
                continue

        # ---------- Build Panel B volume (hotspot paint) ----------
        # -1 = none, else stores rank index (0..K-1) for top tiles
        labels_hot = np.full((Z, Y, X), fill_value=-1, dtype=np.int16)

        def keep_tile(z0,y0,x0,z1,y1,x1):
            if lesion_filter_mode == "center":
                return bool(mask[min(z0+tile_size//2, Z-1), min(y0+tile_size//2, Y-1), min(x0+tile_size//2, X-1)])
            if lesion_filter_mode == "frac":
                sl = mask[z0:z1, y0:y1, x0:x1]
                return (np.count_nonzero(sl) / float(sl.size)) >= float(min_frac)
            # default: any
            return np.any(mask[z0:z1, y0:y1, x0:x1])

        painted_hot = 0
        for rank, (c_zyx, score) in enumerate(top_tiles):
            z, y, x = map(int, c_zyx)
            if not (0 <= z <= Z - 1 and 0 <= y <= Y - 1 and 0 <= x <= X - 1):
                continue
            z0,y0,x0 = z,y,x
            z1,y1,x1 = min(Z, z+tile_size), min(Y, y+tile_size), min(X, x+tile_size)
            if not keep_tile(z0,y0,x0,z1,y1,x1):
                continue
            sl = mask[z0:z1, y0:y1, x0:x1]
            labels_hot[z0:z1, y0:y1, x0:x1][sl] = rank
            painted_hot += int(np.count_nonzero(sl))

        # ---------- Build Panel C volume (subtype paint) ----------
        # -1 = none, else subtype class id 0/1/2
        labels_sub = np.full((Z, Y, X), fill_value=-1, dtype=np.int16)
        painted_sub = 0

        for (c_zyx, score) in top_tiles:
            z,y,x = map(int, c_zyx)
            z0,y0,x0 = z,y,x
            z1,y1,x1 = min(Z, z+tile_size), min(Y, y+tile_size), min(X, x+tile_size)
            if not keep_tile(z0,y0,x0,z1,y1,x1):
                continue
            sl = mask[z0:z1, y0:y1, x0:x1]
            if not np.any(sl):
                continue

            if c_zyx in subtype_by_coord:
                lab_name, conf, probs = subtype_by_coord[c_zyx]
                # map name to subtype id for coloring
                lab_id = {v:k for k,v in SUBTYPE_ID2NAME.items()}.get(lab_name, -1)
            else:
                lab_id = -1

            if lab_id >= 0:
                labels_sub[z0:z1, y0:y1, x0:x1][sl] = lab_id
                painted_sub += int(np.count_nonzero(sl))

        if debug:
            print(f"[{pid_raw}] top_k={top_k} painted_hot_vox={painted_hot}, painted_sub_vox={painted_sub}")
            if subtype_by_coord:
                for c, (nm, conf, _) in subtype_by_coord.items():
                    print(f"  subtype @ {c}: {nm} (conf={conf:.3f})")

        # ---------- Plot 3 panels ----------
        fig = plt.figure(figsize=(19.5, 6))
        ax1 = fig.add_subplot(1,3,1, projection="3d")
        ax2 = fig.add_subplot(1,3,2, projection="3d")
        ax3 = fig.add_subplot(1,3,3, projection="3d")
        ax1.set_title(f"{pid_raw} • PET Lesion (mask)")
        ax2.set_title(f"{pid_raw} • Top-{top_k} Hotspots (heat rank)")
        ax3.set_title(f"{pid_raw} • Inferred H&E subtype on hotspots (top-k only)")

        # Panel A: lesion voxels colored by intensity
        normed = (vol - np.nanmin(vol)) / (np.nanmax(vol) - np.nanmin(vol) + 1e-8)
        rgba = plt.cm.hot(normed)
        rgba[..., 3] = 1.0
        ax1.voxels(np.transpose(mask,(2,1,0)), facecolors=np.transpose(rgba,(2,1,0,3)), edgecolors=None)
        mappable = plt.cm.ScalarMappable(cmap="hot")
        mappable.set_array(vol[mask])
        cbar = fig.colorbar(mappable, ax=ax1, fraction=0.02, pad=0.04, location="left")
        cbar.set_label("PET Intensity", fontsize=12)

        base_rgb = np.array([0.8,0.8,0.85], dtype=float)

        # Panel B: hotspots (rank-based coloring)
        occ_b = mask.copy()
        face_b = np.zeros(occ_b.shape + (4,), dtype=float)
        face_b[occ_b,:3] = base_rgb
        face_b[occ_b,3] = 0.06

        # rank colors: darker for higher rank (0 is top)
        # Use a simple colormap on rank
        K = len(top_tiles)
        for r in range(K):
            sel = (labels_hot == r) & occ_b
            if np.any(sel):
                # map rank to color (top=red-ish)
                col = plt.cm.viridis(1.0 - (r / max(1, K-1)))
                face_b[sel,:3] = col[:3]
                face_b[sel,3] = 0.80
        ax2.voxels(np.transpose(occ_b,(2,1,0)), facecolors=np.transpose(face_b,(2,1,0,3)), edgecolors=None)

        # Panel C: subtype colors
        occ_c = mask.copy()
        face_c = np.zeros(occ_c.shape + (4,), dtype=float)
        face_c[occ_c,:3] = base_rgb
        face_c[occ_c,3] = 0.06

        for sid, sname in SUBTYPE_ID2NAME.items():
            sel = (labels_sub == sid) & occ_c
            if np.any(sel):
                rgb = np.array(mcolors.to_rgb(SUBTYPE_COLORS.get(sname, "#aaaaaa")), dtype=float)
                face_c[sel,:3] = rgb
                face_c[sel,3] = 0.85
        ax3.voxels(np.transpose(occ_c,(2,1,0)), facecolors=np.transpose(face_c,(2,1,0,3)), edgecolors=None)

        # Sync axes to lesion extent
        zmin, ymin, xmin = lesion_coords.min(axis=0)
        zmax, ymax, xmax = lesion_coords.max(axis=0)
        cx = (xmin+xmax)/2.0
        cy = (ymin+ymax)/2.0
        cz = (zmin+zmax)/2.0
        max_range = max(xmax-xmin, ymax-ymin, zmax-zmin)/2.0
        limit = max_range * 1.2
        xlim=(cx-limit,cx+limit); ylim=(cy-limit,cy+limit); zlim=(cz-limit,cz+limit)

        for ax in (ax1,ax2,ax3):
            ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_zlim(*zlim)
            ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
            ax.set_xticks(ax.get_xlim()); ax.set_yticks(ax.get_ylim()); ax.set_zticks(ax.get_zlim())
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.0f'))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.0f'))
            ax.zaxis.set_major_formatter(FormatStrFormatter('%.0f'))

        # Legends
        # Panel B legend (rank)
        rank_patches = []
        for r, (c, sc) in enumerate(top_tiles[:min(5, len(top_tiles))]):  # show first 5 ranks
            col = plt.cm.viridis(1.0 - (r / max(1, len(top_tiles)-1)))
            rank_patches.append(Patch(color=col, label=f"rank {r+1}: {c}"))
        if rank_patches:
            ax2.legend(handles=rank_patches, title="Hotspot ranks (coord)", bbox_to_anchor=(1.05,1), loc="upper left")

        # Panel C legend (subtypes)
        sub_patches = []
        for sid, sname in SUBTYPE_ID2NAME.items():
            sub_patches.append(Patch(color=SUBTYPE_COLORS[sname], label=sname))
        sub_patches.append(Patch(color=SUBTYPE_COLORS["unknown"], label="unknown (not in top_pet_tiles)"))
        ax3.legend(handles=sub_patches, title="Inferred subtype", bbox_to_anchor=(1.05,1), loc="upper left")

        plt.tight_layout()

        out_path = out_dir / f"{pid_raw}_pet_hotspots_top{top_k}.png"
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        print(f"✅ Saved: {out_path}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_csv", required=True, help="pet_only_test_predictions_with_tile_subtype.csv")
    ap.add_argument("--nii_folder", required=True, help="Folder containing PET NIfTI volumes")
    ap.add_argument("--out_dir", required=True, help="Output folder for PNGs")
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument("--tile_size", type=int, default=5)
    ap.add_argument("--lesion_threshold", type=float, default=0.05)
    ap.add_argument("--mask_percentile", type=float, default=None)
    ap.add_argument("--lesion_filter_mode", type=str, default="any", choices=["any","center","frac"])
    ap.add_argument("--min_frac", type=float, default=0.10)
    ap.add_argument("--no_debug", action="store_true")
    args = ap.parse_args()

    plot_pet_only_hotspots_from_csv(
        pred_csv=args.pred_csv,
        nii_folder=args.nii_folder,
        out_dir=args.out_dir,
        top_k=args.top_k,
        tile_size=args.tile_size,
        lesion_threshold=args.lesion_threshold,
        mask_percentile=args.mask_percentile,
        lesion_filter_mode=args.lesion_filter_mode,
        min_frac=args.min_frac,
        debug=(not args.no_debug),
    )

if __name__ == "__main__":
    main()
