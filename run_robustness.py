import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

from provwm.adapters.dwtdctsvd import DWTDCTSVD
from provwm.adapters.stegastamp import StegaStampSubstrate
from provwm.adapters.pixelseal import PixelSealSubstrate
from harness.sweep import run_sweep
from harness.attacks.distortion import STRENGTH_RANGES, GEOMETRIC, make_attack

PAYLOAD = 94
STRENGTHS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

SQUARE_SIZE = 400
STEGA_CKPT = "/content/StegaStamp-pytorch/asset/best.pth"
STEGA_REPO = "/content/StegaStamp-pytorch"

PIXELSEAL_REPO = "/content/videoseal"


def build_config(name):
    if name == "dwtdctsvd":
        # locked to 400 for the head-to-head: identical covers across all substrates
        return (lambda n: DWTDCTSVD(n_bits=n)), SQUARE_SIZE, "DWT-DCT-SVD"
    if name == "stegastamp":
        sub = StegaStampSubstrate(ckpt_path=STEGA_CKPT, n_bits=PAYLOAD,
                                  repo_path=STEGA_REPO)  # device auto: GPU on Colab
        def make(n, _sub=sub):
            _sub.n_bits = n
            return _sub
        return make, SQUARE_SIZE, "StegaStamp (jsrdcht)"
    if name == "pixelseal":
        sub = PixelSealSubstrate(n_bits=PAYLOAD, repo_path=PIXELSEAL_REPO)
        def make(n, _sub=sub):
            _sub.n_bits = n
            return _sub
        return make, SQUARE_SIZE, "PixelSeal"
    raise SystemExit(f"substrat tak dikenal: {name}")


def load_images(folder, resize=None):
    paths = sorted(Path(folder).glob("*.png")) + sorted(Path(folder).glob("*.jpg"))
    out = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        if resize:
            im = ImageOps.fit(im, (resize, resize))
        out.append((p.name, np.array(im)))
    return out


def main(name="dwtdctsvd", folder="data/samples"):
    make_substrate, resize, label = build_config(name)
    images = load_images(folder, resize=resize)
    if not images:
        print(f"Tidak ada gambar di {folder}"); return
    Path("results").mkdir(exist_ok=True)

    rows = []
    for atk in STRENGTH_RANGES:
        for s in STRENGTHS:
            attack = None if s == 0.0 else make_attack(atk, s)
            recs = run_sweep(make_substrate, images, [PAYLOAD], attack=attack)
            rows.append({
                "serangan": atk,
                "kekuatan": s,
                "akurasi_bit": float(np.mean([r["bit_accuracy"] for r in recs])),
                "jenis": "geometrik" if atk in GEOMETRIC else "fotometrik",
            })
    df = pd.DataFrame(rows)
    csv_path = f"results/robustness_{name}.csv"
    df.to_csv(csv_path, index=False)

    piv = df.pivot(index="serangan", columns="kekuatan", values="akurasi_bit")
    print(f"\n=== Robustness {label} (payload {PAYLOAD} bit, {len(images)} gambar) ===")
    header = "Serangan".rjust(12) + " | " + " ".join(f"k={s:g}".rjust(7) for s in STRENGTHS)
    print(header); print("-" * len(header))
    for atk in STRENGTH_RANGES:
        vals = " ".join(f"{piv.loc[atk, s]*100:6.1f}%" for s in STRENGTHS)
        print(f"{atk:>12} | {vals}")

    fig, ax = plt.subplots(figsize=(9, 6))
    cmap = plt.get_cmap("tab10")
    for i, atk in enumerate(STRENGTH_RANGES):
        d = df[df.serangan == atk].sort_values("kekuatan")
        style = "--" if atk in GEOMETRIC else "-"
        ax.plot(d.kekuatan, d.akurasi_bit*100, style, marker="o",
        color=cmap(i % 10), label=atk, alpha=0.75, linewidth=2)
    ax.axhline(50, ls=":", color="black", lw=0.8)
    ax.text(0.01, 51, "tebakan acak (50%)", fontsize=8)
    ax.set_xlabel("Kekuatan Serangan (relatif, 0–1)")
    ax.set_ylabel("Akurasi Bit (%)")
    ax.set_title(f"Robustness vs Kekuatan Serangan (payload {PAYLOAD} bit) — {label}")
    ax.set_ylim(40, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Serangan (— fotometrik, -- geometrik)", ncol=2, fontsize=8)
    fig.tight_layout()
    png_path = f"results/robustness_{name}.png"
    fig.savefig(png_path, dpi=150)
    print(f"\nDisimpan: {csv_path} & {png_path}")


if __name__ == "__main__":
    # usage: {python run_robustness.py [substrat] [folder]} , substrat: dwtdctsvd (default) | stegastamp
    name = sys.argv[1] if len(sys.argv) > 1 else "dwtdctsvd"
    folder = sys.argv[2] if len(sys.argv) > 2 else "data/samples"
    main(name, folder)