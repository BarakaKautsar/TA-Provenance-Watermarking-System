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
    fig, axes = plt.subplots(2, n + 1, figsize=(4 * (n + 1), 8.6))

    axes[0, 0].imshow(img)
    axes[0, 0].set_title("Gambar Asli", fontsize=11)
    for ax, (label, wm, _, p, s, _) in zip(axes[0, 1:], results):
        ax.imshow(wm)
        ax.set_title(f"{label}\nPSNR {p:.1f} dB · SSIM {s:.3f}", fontsize=10)

   # shared color scale
    all_resid = np.concatenate([r[2].ravel() for r in results])
    vmax = float(np.percentile(all_resid, 99))   # robust cap; see note below

    axes[1, 0].text(0.5, 0.5, "Peta\nResidual", ha="center", va="center",
                    fontsize=12, transform=axes[1, 0].transAxes)
    for ax, (label, _, resid, _, _, mx) in zip(axes[1, 1:], results):
        im = ax.imshow(resid, cmap="inferno", vmin=0, vmax=vmax)
        ax.set_title(f"maks Δ = {mx:.0f}", fontsize=10)
    fig.colorbar(im, ax=axes[1, 1:].tolist(), fraction=0.046, pad=0.04,
                 label="Selisih intensitas (skala bersama)")

    for ax in axes.ravel():
        ax.axis("off")

    fig.suptitle(
        f"Gambar Ber-watermark & Residual per Substrat (payload {PAYLOAD} bit, {SIZE}x{SIZE})  —  "
        f"warna residual dinormalisasi per-panel; bandingkan angka 'maks Δ', bukan warna",
        fontsize=12,
    )
    fig.tight_layout()
    Path("results").mkdir(exist_ok=True)
    out = f"results/residuals_compare_{Path(path).stem}.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"Disimpan: {out}")
    for label, _, _, p, s, mx in results:
        print(f"  {label:14} PSNR={p:5.1f} dB  SSIM={s:.3f}  maks Δ={mx:.0f}")


if __name__ == "__main__":
    # usage: python compare_residuals.py [path]   (default: first cached DiffusionDB cover)
    path = sys.argv[1] if len(sys.argv) > 1 else "data/diffusiondb/ddb_000.png"
    main(path)