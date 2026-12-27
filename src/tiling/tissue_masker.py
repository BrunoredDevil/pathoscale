from typing import List, Tuple
import cv2
import numpy as np
import tifffile


def get_tissue_tile_coords(
    wsi_path: str, tile_size: int = 512, min_tissue_ratio: float = 0.25
) -> Tuple[List[Tuple[int, int]], float]:
    """Return Level-0 (x, y) coordinates of tissue-bearing tiles and % skipped."""
    with tifffile.TiffFile(wsi_path) as tif:
        level0_shape = tif.series[0].levels[0].shape
        thumb = tif.series[0].levels[-1].asarray()

    hsv = cv2.cvtColor(thumb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    scale_y = level0_shape[0] / thumb.shape[0]
    scale_x = level0_shape[1] / thumb.shape[1]
    thumb_tile_h = max(1, int(round(tile_size / scale_y)))
    thumb_tile_w = max(1, int(round(tile_size / scale_x)))

    coords: List[Tuple[int, int]] = []
    total_tiles = 0
    for y0 in range(0, level0_shape[0] - tile_size + 1, tile_size):
        ty = min(int(round(y0 / scale_y)), mask.shape[0] - thumb_tile_h)
        for x0 in range(0, level0_shape[1] - tile_size + 1, tile_size):
            total_tiles += 1
            tx = min(int(round(x0 / scale_x)), mask.shape[1] - thumb_tile_w)
            patch_mask = mask[ty : ty + thumb_tile_h, tx : tx + thumb_tile_w]
            if np.mean(patch_mask > 0) >= min_tissue_ratio:
                coords.append((x0, y0))

    skipped_pct = 100.0 * (1.0 - len(coords) / max(1, total_tiles))
    return coords, skipped_pct
