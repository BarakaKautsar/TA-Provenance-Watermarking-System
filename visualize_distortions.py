import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from harness.attacks.distortion import STRENGTH_RANGES, GEOMETRIC, make_attack, _absolute


def main(path, strength=0.8, size=None):
    pil = Image.open(path).convert("RGB")
    if size:
        pil = ImageOps.fit(pil, (size, size))
    img = np.array(pil)

    panels = [("asli", img, None)]
    for atk in STRENGTH_RANGES:
        panels.append((atk, make_attack(atk, strength)(img), _absolute(strength, atk)))

    n = len(panels)  # 9
    cols, rows = 3, 3
    fig, axes = plt.subplots(rows, cols, figsize=(12, 12))
    for ax, (name, im, absval) in zip(axes.ravel(), panels):
        ax.imshow(im)
        if name == "asli":
            ax.set_title("Gambar Asli", fontsize=12, fontweight="bold")
        else:
            jenis = "geometrik" if name in GEOMETRIC else "fotometrik"
            ax.set_title(f"{name}  (nilai={absval:g})\n[{jenis}]", fontsize=11)
        ax.axis("off")

    canvas = f" | kanvas {size}x{size}" if size else ""
    fig.suptitle(f"Serangan Distorsi WAVES pada kekuatan relatif = {strength:g}{canvas}",
                 fontsize=15, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    Path("results").mkdir(exist_ok=True)
    tag = f"_{size}" if size else ""
    out = f"results/distortions_{Path(path).stem}_k{strength:g}{tag}.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"Disimpan: {out}")


if __name__ == "__main__":
    # usage: python visualize_distortions.py <path> [strength] [size]
    #   size (optional): square canvas to fit before attacking, e.g. 400 for StegaStamp
    path = sys.argv[1]
    s = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
    sz = int(sys.argv[3]) if len(sys.argv) > 3 else None
    main(path, s, sz)