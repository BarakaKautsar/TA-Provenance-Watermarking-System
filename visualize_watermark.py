import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from provwm.adapters.dwtdctsvd import DWTDCTSVD
from provwm.adapters.stegastamp import StegaStampSubstrate
from provwm.adapters.pixelseal import PixelSealSubstrate

from harness.metrics import psnr, ssim

PAYLOAD_FLOOR = 94
STEGA_SIZE = 400
STEGA_CKPT = "/content/StegaStamp-pytorch/asset/best.pth"
STEGA_REPO = "/content/StegaStamp-pytorch"
PIXELSEAL_REPO = "/content/videoseal"


def build(name, n_bits):
    if name == "dwtdctsvd":
        return DWTDCTSVD(n_bits=n_bits), None, "DWT-DCT-SVD"
    if name == "stegastamp":
        sub = StegaStampSubstrate(ckpt_path=STEGA_CKPT, n_bits=n_bits,
                                  repo_path=STEGA_REPO)
        return sub, STEGA_SIZE, "StegaStamp (jsrdcht)"
    if name == "stegastamp":
        sub = StegaStampSubstrate(ckpt_path=STEGA_CKPT, n_bits=n_bits,
                                  repo_path=STEGA_REPO)
        return sub, STEGA_SIZE, "StegaStamp (jsrdcht)"
    if name == "pixelseal":
        sub = PixelSealSubstrate(n_bits=n_bits, repo_path=PIXELSEAL_REPO)
        return sub, STEGA_SIZE, "PixelSeal"
    raise SystemExit(f"substrat tak dikenal: {name}")


def main(name="dwtdctsvd", path=None, n_bits=None):
    if n_bits is None:
        n_bits = 256 if name == "dwtdctsvd" else PAYLOAD_FLOOR
    sub, resize, label = build(name, n_bits)

    pil = Image.open(path).convert("RGB")
    if resize:
        pil = ImageOps.fit(pil, (resize, resize))
    img = np.array(pil)

    rng = np.random.default_rng(0)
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

    fig.suptitle(f"{label}  |  payload = {n_bits} bit  |  "
                 f"PSNR = {p:.1f} dB  |  SSIM = {s:.3f}", fontsize=13)
    fig.tight_layout()
    Path("results").mkdir(exist_ok=True)
    out = f"results/visual_{name}_{Path(path).stem}_{n_bits}bit.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"Disimpan: {out}  (PSNR={p:.1f} dB, SSIM={s:.3f})")


if __name__ == "__main__":
    # usage: python visualize_watermark.py [substrat] [path] [n_bits]
    #   substrat: dwtdctsvd (default) | stegastamp
    name = sys.argv[1] if len(sys.argv) > 1 else "dwtdctsvd"
    path = sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else None
    main(name, path, n)