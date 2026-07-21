import numpy as np
import torch
import torch.nn.functional as F

def rasterize_tiles_to_volume(
    vol_shape,
    tile_centers_zyx,
    heat_tiles,
    tile_size: int = 5,
    mask: np.ndarray | None = None,
    normalize: bool = True,
):
    """
    Convert tile-level heat scores into a voxel-level heatmap H(Z,Y,X) by "painting" each tile score
    into its SxSxS footprint.

    Args:
      vol_shape: tuple (Z,Y,X)
      tile_centers_zyx: (N,3) int centers in original volume coordinates
      heat_tiles: (N,) float scores (can be any nonnegative values; typically sums to ~1)
      tile_size: tile edge length S
      mask: optional (Z,Y,X) binary mask (e.g., oesophagus); heat outside mask is zeroed
      normalize: if True, rescales H to [0,1] by max within mask

    Returns:
      H: (Z,Y,X) float32 heatmap
    """
    Z, Y, X = map(int, vol_shape)
    S = int(tile_size)
    half = S // 2
    H = np.zeros((Z, Y, X), dtype=np.float32)

    tile_centers_zyx = np.asarray(tile_centers_zyx, dtype=np.int64)
    heat_tiles = np.asarray(heat_tiles, dtype=np.float32)

    for (z, y, x), w in zip(tile_centers_zyx, heat_tiles):
        z0, z1 = max(0, z - half), min(Z, z + half + 1)
        y0, y1 = max(0, y - half), min(Y, y + half + 1)
        x0, x1 = max(0, x - half), min(X, x + half + 1)
        H[z0:z1, y0:y1, x0:x1] += float(w)

    if mask is not None:
        H *= (mask > 0).astype(np.float32)

    if normalize:
        denom = float(H.max())
        if denom > 0:
            H /= denom

    return H

def gaussian_smooth3d_torch(H: np.ndarray, sigma: float = 1.0, truncate: float = 3.0) -> np.ndarray:
    """
    Optional smoothing without SciPy: apply a separable 3D Gaussian using torch conv3d.
    This reduces block artifacts from tile painting.

    Args:
      H: (Z,Y,X) float32
      sigma: gaussian std in voxels
      truncate: kernel radius = truncate*sigma

    Returns:
      H_smooth: (Z,Y,X) float32
    """
    if sigma <= 0:
        return H.astype(np.float32, copy=False)

    radius = int(max(1, round(truncate * sigma)))
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32)
    g = torch.exp(-(xs ** 2) / (2 * sigma * sigma))
    g = g / g.sum()

    # Separable conv: Z then Y then X
    t = torch.from_numpy(H.astype(np.float32)).unsqueeze(0).unsqueeze(0)  # (1,1,Z,Y,X)
    t = t.contiguous()

    kz = g.view(1, 1, -1, 1, 1)
    ky = g.view(1, 1, 1, -1, 1)
    kx = g.view(1, 1, 1, 1, -1)

    t = F.conv3d(t, kz, padding=(radius, 0, 0))
    t = F.conv3d(t, ky, padding=(0, radius, 0))
    t = F.conv3d(t, kx, padding=(0, 0, radius))

    out = t.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
    return out
