import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from provwm.adapters.dwtdctsvd import DWTDCTSVD
from harness.sweep import run_sweep
from harness.attacks.distortion import STRENGTH_RANGES, GEOMETRIC, make_attack

PAYLOAD = 94
STRENGTHS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]


def load_images(folder):
    paths = sorted(Path(folder).glob("*.png")) + sorted(Path(folder).glob("*.jpg"))
    return [(p.name, np.array(Image.open(p).convert("RGB"))) for p in paths]


def main(folder="data/samples"):
    images = load_images(folder)
    if not images:
        print(f"Tidak ada gambar di {folder}"); return
    Path("results").mkdir(exist_ok=True)

    rows = []
    for atk in STRENGTH_RANGES:
        for s in STRENGTHS:
            attack = None if s == 0.0 else make_attack(atk, s)
            recs = run_sweep(lambda n: DWTDCTSVD(n_bits=n), images, [PAYLOAD], attack=attack)
            rows.append({
                "serangan": atk,
                "kekuatan": s,
                "akurasi_bit": float(np.mean([r["bit_accuracy"] for r in recs])),
                "jenis": "geometrik" if atk in GEOMETRIC else "fotometrik",
            })
    df = pd.DataFrame(rows)
    df.to_csv("results/robustness.csv", index=False)

    piv = df.pivot(index="serangan", columns="kekuatan", values="akurasi_bit")
    print(f"\n=== Robustness DWT-DCT-SVD (payload {PAYLOAD} bit, {len(images)} gambar) ===")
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
                color=cmap(i % 10), label=atk)
    ax.axhline(50, ls=":", color="black", lw=0.8)
    ax.text(0.01, 51, "tebakan acak (50%)", fontsize=8)
    ax.set_xlabel("Kekuatan Serangan (relatif, 0–1)")
    ax.set_ylabel("Akurasi Bit (%)")
    ax.set_title(f"Robustness vs Kekuatan Serangan (payload {PAYLOAD} bit) — DWT-DCT-SVD")
    ax.set_ylim(40, 102)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Serangan (— fotometrik, -- geometrik)", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig("results/robustness.png", dpi=150)
    print("\nDisimpan: results/robustness.csv & results/robustness.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/samples")