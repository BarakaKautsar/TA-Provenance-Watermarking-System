import sys
from pathlib import Path
import numpy as np
import pandas as pd

from run_robustness import build_config, load_images, PAYLOAD
from harness.sweep import run_sweep


def main(name="pixelseal", folder="data/diffusiondb"):
    make_substrate, resize, label = build_config(name)
    images = load_images(folder, resize=resize)
    if not images:
        print(f"Tidak ada gambar di {folder}"); return
    Path("results").mkdir(exist_ok=True)

    recs = run_sweep(make_substrate, images, [PAYLOAD], attack=None)
    df = pd.DataFrame([{"gambar": r["image"], "psnr": r["psnr"],
                        "ssim": r["ssim"], "akurasi_bit": r["bit_accuracy"]}
                       for r in recs])
    csv_path = f"results/imperceptibility_{name}.csv"
    df.to_csv(csv_path, index=False)

    print(f"\n=== Imperceptibility {label} (payload {PAYLOAD} bit, {len(images)} gambar) ===")
    print(f"  PSNR : {df.psnr.mean():6.2f} dB  (± {df.psnr.std():.2f})")
    print(f"  SSIM : {df.ssim.mean():6.4f}  (± {df.ssim.std():.4f})")
    print(f"  Disimpan: {csv_path}")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "pixelseal"
    folder = sys.argv[2] if len(sys.argv) > 2 else "data/diffusiondb"
    main(name, folder)