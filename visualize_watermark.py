import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from provwm.adapters.dwtdctsvd import DWTDCTSVD
from harness.metrics import psnr, ssim


def main(path, n_bits=256):
    img = np.array(Image.open(path).convert("RGB"))
    rng = np.random.default_rng(0)
    sub = DWTDCTSVD(n_bits=n_bits)
    bits = rng.integers(0, 2, n_bits).astype(np.uint8)
    wm = sub.encode(img, bits)

    residual = np.abs(wm.astype(float) - img.astype(float)).mean(axis=2)
    p, s = psnr(img, wm), ssim(img, wm)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img); axes[0].set_title("Gambar Asli")
    axes[1].imshow(wm);  axes[1].set_title("Gambar Ber-watermark")
    im = axes[2].imshow(residual, cmap="inferno")
    axes[2].set_title("Peta Residual (|watermarked - asli|)")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04, label="Selisih intensitas")
    for a in axes:
        a.axis("off")

    fig.suptitle(f"DWT-DCT-SVD  |  payload = {n_bits} bit  |  "
                 f"PSNR = {p:.1f} dB  |  SSIM = {s:.3f}", fontsize=13)
    fig.tight_layout()
    Path("results").mkdir(exist_ok=True)
    out = f"results/visual_{Path(path).stem}_{n_bits}bit.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"Disimpan: {out}  (PSNR={p:.1f} dB, SSIM={s:.3f})")


if __name__ == "__main__":
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    main(path, n)