import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from harness.attacks.distortion import STRENGTH_RANGES, GEOMETRIC

PAYLOAD = 94

SUBSTRATES = [
    ("dwtdctsvd",  "DWT-DCT-SVD", "#4C72B0"),
    ("stegastamp", "StegaStamp",  "#DD8452"),
    ("pixelseal",  "PixelSeal",   "#55A868"),
]
Y_FLOOR = 40
LABEL = {"rotation": "Rotasi", "resizedcrop": "Resized crop", "erasing": "Penghapusan area",
            "brightness": "Kecerahan", "contrast": "Kontras", "blurring": "Gaussian blur",
            "noise": "Gaussian noise", "compression": "Kompresi JPEG"}


def load_results(subs):
    frames = {}
    for name, label, _ in subs:
        path = Path(f"results/robustness_{name}.csv")
        if not path.exists():
            print(f"Lewati {label}: {path} tidak ditemukan")
            continue
        frames[name] = pd.read_csv(path)
    return frames


def main(selected=None):
    subs = [s for s in SUBSTRATES if selected is None or s[0] in selected]
    frames = load_results(subs)
    if not frames:
        print("Tidak ada hasil untuk dibandingkan.")
        return
    present = [s for s in subs if s[0] in frames]
    Path("results").mkdir(exist_ok=True)

    combined = []
    for name, label, _ in present:
        d = frames[name].copy()
        d.insert(0, "substrat", label)
        combined.append(d)
    combined = pd.concat(combined, ignore_index=True)
    combined.to_csv("results/comparison_robustness.csv", index=False)

    attacks = list(STRENGTH_RANGES)
    ncols = 4
    nrows = int(np.ceil(len(attacks) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    for i, atk in enumerate(attacks):
        ax = axes[i]
        for name, label, color in present:
            d = frames[name]
            d = d[d.serangan == atk].sort_values("kekuatan")
            if d.empty:
                continue
            ax.plot(d.kekuatan, d.akurasi_bit * 100, "-o", color=color,
                    label=label, markersize=4, linewidth=1.8)
        ax.axhline(50, ls=":", color="black", lw=0.8)
        jenis = "geometrik" if atk in GEOMETRIC else "fotometrik"
        ax.set_title(f"{LABEL[atk]} ({jenis})", fontsize=10)
        ax.set_ylim(Y_FLOOR, 102)
        ax.grid(True, alpha=0.3)

    for j in range(len(attacks), len(axes)):  # blank any leftover cells
        axes[j].axis("off")

    fig.supxlabel("Kekuatan Serangan (relatif, 0–1)")
    fig.supylabel("Akurasi Bit (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(present),
               bbox_to_anchor=(0.5, 0.955), frameon=False)
    # fig.suptitle(f"Perbandingan Robustness Antar-Metode Watermarking (payload {PAYLOAD} bit)",
    #              fontsize=13, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = "results/comparison_robustness.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")

    maxk = combined.kekuatan.max()
    piv = (combined[combined.kekuatan == maxk]
           .pivot(index="serangan", columns="substrat", values="akurasi_bit")
           .reindex(attacks))
    cols = [label for _, label, _ in present]
    piv = piv[cols]
    print(f"\n=== Akurasi bit @ kekuatan maks (k={maxk:g}, payload {PAYLOAD} bit) ===")
    header = "Serangan".rjust(12) + " | " + " ".join(c.rjust(13) for c in cols)
    print(header)
    print("-" * len(header))
    for atk in attacks:
        vals = " ".join(
            ("      --    " if pd.isna(piv.loc[atk, c]) else f"{piv.loc[atk, c]*100:11.1f}%")
            for c in cols
        )
        print(f"{atk:>12} | {vals}")
    print(f"\nDisimpan: {out} & results/comparison_robustness.csv")


if __name__ == "__main__":
    selected = sys.argv[1:] or None
    main(selected)