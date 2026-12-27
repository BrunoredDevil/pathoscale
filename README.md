\# PathoScale — Gigapixel Digital Pathology Segmentation Pipeline



End-to-end tiling, classical image processing, and batched PyTorch segmentation pipeline built for 50K × 50K Whole Slide Images (WSIs).



\## Pipeline Architecture

1\. Pyramidal BigTIFF WSI Generator (`scripts/generate\_synthetic\_wsi.py`) — streams `512 × 512` tiles into a `50,176 × 50,176` px pyramidal TIFF with a downsampled thumbnail level.

2\. Otsu Thumbnail Tissue Masker (`src/tiling/tissue\_masker.py`) — HSV saturation thresholding + morphological closing on the thumbnail level skips empty glass before Level-0 extraction.

3\. Macenko H\&E Stain Normalizer (`src/stain/macenko.py`) — separates Hematoxylin and Eosin stain vectors in Optical Density space to reduce lab/scanner color variance.

4\. Batched U-Net Inference Benchmark (`benchmarks/benchmark\_inference.py`) — benchmarks `segmentation-models-pytorch` (U-Net / ResNet34) across `512 × 512` tissue tiles with FP32 and CUDA FP16 AMP support.



\## Verified Benchmark Results (50,176 × 50,176 px WSI)

| Metric | Result |

| :--- | :--- |

| Total `512 × 512` grid tiles | 9,604 |

| Tissue tiles detected | 2,893 |

| Glass background skipped (Otsu) | 69.9% |

| Inference device | CPU (PyTorch FP32) |

| Throughput | 5.1 tiles/sec |

| Est. full 50K slide runtime | 566.5 s (\~9.4 min vs. \~31.4 min unmasked) |



\## Quick Start



&#x20;   python -m venv .venv

&#x20;   .\\.venv\\Scripts\\Activate.ps1

&#x20;   pip install -r requirements.txt



&#x20;   python scripts/generate\_synthetic\_wsi.py

&#x20;   python -m benchmarks.benchmark\_inference

