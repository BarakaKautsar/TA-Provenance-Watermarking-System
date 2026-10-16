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

PAYLOAD = 94
SIZE = 400
STEGA_CKPT = "/content/StegaStamp-pytorch/asset/best.pth"
STEGA_REPO = "/content/StegaStamp-pytorch"
PIXELSEAL_REPO = "/content/videoseal"


def build_all():
    return [
        ("DWT-DCT-SVD", DWTDCTSVD(n_bits=PAYLOAD)),
        ("StegaStamp",  StegaStampSubstrate(ckpt_path=STEGA_CKPT, n_bits=PAYLOAD,
                                            repo_path=STEGA_REPO)),
        ("PixelSeal",   PixelSealSubstrate(n_bits=PAYLOAD, repo_path=PIXELSEAL_REPO)),
    ]


def main(path):
    img = np.array(ImageOps.fit(Image.open(path).convert("RGB"), (SIZE, SIZE)))
    bits = np.random.default_rng(0).integers(0, 2, PAYLOAD).astype(np.uint8)

    results = []
    for label, sub in build_all():
        wm = sub.encode(img, bits)
        resid = np.abs(wm.astype(float) - img.astype(float)).mean(axis=2)
        results.append((label, wm, resid, psnr(img, wm), ssim(img, wm), float(resid.max())))

    n = len(results)
    vmax = float(np.percentile(np.concatenate([r[2].ravel() for r in results]), 99))

    fig = plt.figure(figsize=(4 * (n + 1) + 0.8, 8.8), constrained_layout=True)
    gs = fig.add_gridspec(2, n + 2, width_ratios=[1] * (n + 1) + [0.06])

    ax = fig.add_subplot(gs[0, 0]); ax.imshow(img)
    ax.set_title("Gambar Asli", fontsize=11); ax.axis("off")
    for j, (label, wm, _, p, s, _) in enumerate(results, start=1):
        ax = fig.add_subplot(gs[0, j]); ax.imshow(wm)
        ax.set_title(f"{label}\nPSNR {p:.1f} dB · SSIM {s:.3f}", fontsize=10)
        ax.axis("off")

    axl = fig.add_subplot(gs[1, 0]); axl.axis("off")
    axl.text(0.5, 0.5, "Peta\nResidual", ha="center", va="center",
             fontsize=12, transform=axl.transAxes)
    im = None
    for j, (label, _, resid, _, _, mx) in enumerate(results, start=1):
        ax = fig.add_subplot(gs[1, j])
        im = ax.imshow(resid, cmap="inferno", vmin=0, vmax=vmax)
        ax.set_title(f"maks Δ = {mx:.0f}", fontsize=10); ax.axis("off")

    cax = fig.add_subplot(gs[1, n + 1])
    fig.colorbar(im, cax=cax).set_label("Selisih intensitas (skala bersama)")

    fig.suptitle(f"Gambar Ber-watermark & Peta Residual per Metode Watermarking"
                 f"(payload {PAYLOAD} bit, {SIZE}x{SIZE})", fontsize=13)

    Path("results").mkdir(exist_ok=True)
    out = f"results/residuals_compare_{Path(path).stem}.png"
    fig.savefig(out, dpi=130)
    print(f"Disimpan: {out}")
    for label, _, _, p, s, mx in results:
        print(f"  {label:14} PSNR={p:5.1f} dB  SSIM={s:.3f}  maks Δ={mx:.0f}")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/diffusiondb/ddb_000.png"
    main(path)