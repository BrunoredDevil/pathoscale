import numpy as np

HERef = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
MAXCRef = np.array([1.9705, 1.0308])


def normalize_macenko(
    img_rgb: np.ndarray, Io: float = 240.0, alpha: float = 1.0, beta: float = 0.15
) -> np.ndarray:
    h, w, _ = img_rgb.shape
    flat = img_rgb.reshape(-1, 3).astype(np.float32)
    od = -np.log10((flat + 1.0) / Io)

    od_hat = od[np.all(od >= beta, axis=1)]
    if len(od_hat) < 10:
        return img_rgb

    _, eigvecs = np.linalg.eigh(np.cov(od_hat.T))
    plane = eigvecs[:, [2, 1]]
    proj = od_hat @ plane
    phi = np.arctan2(proj[:, 1], proj[:, 0])

    min_phi = np.percentile(phi, alpha)
    max_phi = np.percentile(phi, 100.0 - alpha)
    v1 = plane @ np.array([np.cos(min_phi), np.sin(min_phi)])
    v2 = plane @ np.array([np.cos(max_phi), np.sin(max_phi)])

    HE = np.array([v1, v2]).T if v1[0] > v2[0] else np.array([v2, v1]).T
    C, _, _, _ = np.linalg.lstsq(HE, od.T, rcond=None)
    maxC = np.percentile(C, 99.0, axis=1)
    maxC = np.where(maxC == 0, 1.0, maxC)

    C_norm = C * (MAXCRef[:, None] / maxC[:, None])
    out = Io * np.exp(-np.log(10.0) * (HERef @ C_norm))
    return np.clip(out.T.reshape(h, w, 3), 0, 255).astype(np.uint8)
