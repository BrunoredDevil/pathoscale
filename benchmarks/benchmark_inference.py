import time
import numpy as np
import torch
import segmentation_models_pytorch as smp

from src.stain.macenko import normalize_macenko
from src.tiling.tissue_masker import get_tissue_tile_coords

WSI_PATH = "data/synthetic_50k.tif"
BATCH_SIZE = 16
NUM_BATCHES = 10


def run_benchmark(
    model: torch.nn.Module, device: torch.device, x: torch.Tensor, use_fp16: bool
) -> tuple[float, float]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(NUM_BATCHES):
            with torch.amp.autocast(device_type=device.type, enabled=use_fp16):
                _ = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    tiles_per_sec = (BATCH_SIZE * NUM_BATCHES) / elapsed
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    return tiles_per_sec, vram_mb


def main() -> None:
    coords, skipped_pct = get_tissue_tile_coords(WSI_PATH)
    print(f"Tissue tiles detected: {len(coords)} | Background skipped: {skipped_pct:.1f}%")

    sample = np.full((512, 512, 3), [210, 160, 195], dtype=np.uint8)
    _ = normalize_macenko(sample)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")
    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=2).to(device).eval()
    x = torch.randn(BATCH_SIZE, 3, 512, 512, device=device)

    fp32_tps, fp32_vram = run_benchmark(model, device, x, use_fp16=False)
    print(f"FP32 | {fp32_tps:.1f} tiles/sec | Peak VRAM: {fp32_vram:.1f} MB | Est. 50K slide: {len(coords)/fp32_tps:.1f}s")

    if device.type == "cuda":
        fp16_tps, fp16_vram = run_benchmark(model, device, x, use_fp16=True)
        print(f"FP16 | {fp16_tps:.1f} tiles/sec | Peak VRAM: {fp16_vram:.1f} MB | Est. 50K slide: {len(coords)/fp16_tps:.1f}s")


if __name__ == "__main__":
    main()
