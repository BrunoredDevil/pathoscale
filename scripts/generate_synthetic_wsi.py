from pathlib import Path
import cv2
import numpy as np
import tifffile

TILE_SIZE = 512
GRID_TILES = 98  # 98 * 512 = 50,176 x 50,176 px
OUT_PATH = Path("data/synthetic_50k.tif")


def make_glass_tile(rng: np.random.Generator) -> np.ndarray:
    base = np.full((TILE_SIZE, TILE_SIZE, 3), [243, 241, 245], dtype=np.uint8)
    noise = rng.integers(-3, 4, size=base.shape, dtype=np.int16)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def make_tissue_tile(rng: np.random.Generator) -> np.ndarray:
    tile = np.full((TILE_SIZE, TILE_SIZE, 3), [218, 168, 198], dtype=np.uint8)
    for _ in range(140):
        cx, cy = int(rng.integers(8, TILE_SIZE - 8)), int(rng.integers(8, TILE_SIZE - 8))
        rx, ry = int(rng.integers(4, 11)), int(rng.integers(4, 10))
        angle = int(rng.integers(0, 180))
        cv2.ellipse(tile, (cx, cy), (rx, ry), angle, 0, 360, (82, 42, 122), -1)
    return tile


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    glass_tile = make_glass_tile(rng)
    tissue_tile = make_tissue_tile(rng)

    yy, xx = np.ogrid[:GRID_TILES, :GRID_TILES]
    is_tissue = ((xx - GRID_TILES / 2) ** 2 + (yy - GRID_TILES / 2) ** 2) <= (GRID_TILES * 0.31) ** 2

    def tile_stream():
        for r in range(GRID_TILES):
            for c in range(GRID_TILES):
                yield tissue_tile if is_tissue[r, c] else glass_tile

    thumb_tile = cv2.resize(tissue_tile, (32, 32))
    blank_thumb = cv2.resize(glass_tile, (32, 32))
    thumb = np.zeros((GRID_TILES * 32, GRID_TILES * 32, 3), dtype=np.uint8)
    for r in range(GRID_TILES):
        for c in range(GRID_TILES):
            thumb[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32] = (
                thumb_tile if is_tissue[r, c] else blank_thumb
            )

    full_dim = GRID_TILES * TILE_SIZE
    with tifffile.TiffWriter(OUT_PATH, bigtiff=True) as tif:
        tif.write(
            tile_stream(),
            shape=(full_dim, full_dim, 3),
            dtype=np.uint8,
            tile=(TILE_SIZE, TILE_SIZE),
            compression="zlib",
            subifds=1,
            photometric="rgb",
        )
        tif.write(thumb, subfiletype=1, tile=(256, 256), compression="zlib", photometric="rgb")

    print(f"Generated {full_dim}x{full_dim} pyramidal WSI at {OUT_PATH}")


if __name__ == "__main__":
    main()
