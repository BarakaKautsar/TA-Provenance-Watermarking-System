import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from harness.attacks.distortion import STRENGTH_RANGES, make_attack

ATTACK_LABELS = {"rotation": "Rotasi", "resizedcrop": "Resized crop", "erasing": "Penghapusan area",
            "brightness": "Kecerahan", "contrast": "Kontras", "blurring": "Gaussian blur",
            "noise": "Gaussian noise", "compression": "Kompresi JPEG"}

KS = [0.2, 0.4, 0.6, 0.8, 1.0]


def main(path, size=None):
    pil = Image.open(path).convert("RGB")
    if size:
        pil = ImageOps.fit(pil, (size, size))
    img = np.array(pil)

    rows = list(STRENGTH_RANGES)
    fig, axes = plt.subplots(len(rows), len(KS) + 1,
                             figsize=(2.1 * (len(KS) + 1), 2.3 * len(rows)))
    for ri, atk in enumerate(rows):
        for ci in range(len(KS) + 1):
            ax = axes[ri, ci]
            if ci == 0:
                ax.imshow(img)
                ax.set_ylabel(ATTACK_LABELS[atk], fontsize=10, rotation=90, labelpad=8)
                if ri == 0:
                    ax.set_title("Tanpa serangan", fontsize=10)
            else:
                k = KS[ci - 1]
                ax.imshow(make_attack(atk, k, seed=0)(img))
                if ri == 0:
                    ax.set_title(f"k = {k}", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])

    fig.supxlabel("Kekuatan serangan (k)", fontsize=11)
    fig.tight_layout()
    Path("results").mkdir(exist_ok=True)
    out = f"results/attack_grid_{Path(path).stem}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Disimpan: {out}")


if __name__ == "__main__":
    # usage: python visualize_distortions.py <path> [size]
    path = sys.argv[1]
    size = int(sys.argv[2]) if len(sys.argv) > 2 else None
    main(path, size)