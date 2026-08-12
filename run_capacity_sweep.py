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

PAYLOAD_SIZES = [94, 128, 256, 384, 512, 768]


def load_images(folder):
    paths = sorted(Path(folder).glob("*.png")) + sorted(Path(folder).glob("*.jpg"))
    return [(p.name, np.array(Image.open(p).convert("RGB"))) for p in paths]


def main(folder="data/samples"):
    images = load_images(folder)
    if not images:
        print(f"No images in {folder}"); return
    Path("results").mkdir(exist_ok=True)

    records = run_sweep(lambda n: DWTDCTSVD(n_bits=n), images, PAYLOAD_SIZES)
    df = pd.DataFrame(records)
    df.to_csv("results/capacity_sweep.csv", index=False)

    # aggregate: mean across images per payload size
    agg = df.groupby("payload_bits").agg(
        akurasi_bit=("bit_accuracy", "mean"),
        psnr=("psnr", "mean"),
        ssim=("ssim", "mean"),
        n_gambar=("image", "count"),
    ).reset_index()

    # ---- Indonesian summary table ----
    print("\n=== Ringkasan Sweep Kapasitas (DWT-DCT-SVD, tanpa serangan) ===")
    print(f"{'Ukuran Payload (bit)':>20} | {'Akurasi Bit (%)':>16} | "
          f"{'PSNR (dB)':>10} | {'SSIM':>6} | {'Jumlah Gambar':>12}")
    print("-" * 78)
    for _, r in agg.iterrows():
        print(f"{int(r.payload_bits):>20} | {r.akurasi_bit*100:>16.1f} | "
              f"{r.psnr:>10.2f} | {r.ssim:>6.3f} | {int(r.n_gambar):>12}")


    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    #imperceptibility (PSNR left, SSIM right)
    ax1.plot(agg.payload_bits, agg.psnr, "o-", color="tab:blue", label="PSNR")
    ax1.set_ylabel("PSNR (dB)", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax1b = ax1.twinx()
    ax1b.plot(agg.payload_bits, agg.ssim, "s--", color="tab:green", label="SSIM")
    ax1b.set_ylabel("SSIM", color="tab:green")
    ax1b.tick_params(axis="y", labelcolor="tab:green")
    ax1.set_title("Kapasitas vs Imperceptibility — DWT-DCT-SVD")
    ax1.grid(True, alpha=0.3)

    # bit accuracy
    ax2.plot(agg.payload_bits, agg.akurasi_bit*100, "^-", color="tab:red")
    ax2.set_ylabel("Akurasi Bit (%)")
    ax2.set_xlabel("Ukuran Payload (bit)")
    ax2.set_ylim(min(90, agg.akurasi_bit.min()*100 - 2), 100.5)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig("results/capacity_sweep.png", dpi=150)
    print("\nDisimpan: results/capacity_sweep.csv  &  results/capacity_sweep.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/samples")