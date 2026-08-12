
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from provwm.adapters.dwtdctsvd import DWTDCTSVD

N_BITS = 94


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def jpeg(arr, q):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "JPEG", quality=q)
    return np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def main(folder):
    paths = sorted(Path(folder).glob("*.png")) + sorted(Path(folder).glob("*.jpg"))
    if not paths:
        print(f"No images found in {folder}")
        return

    rng = np.random.default_rng(0)
    sub = DWTDCTSVD(n_bits=N_BITS)  # default Q

    print(f"{'image':<20} {'size':>11} {'clean':>7} {'PSNR':>7} {'JPEG75':>7}")
    print("-" * 56)
    clean_accs, psnrs, jpeg_accs = [], [], []
    for p in paths:
        img = np.array(Image.open(p).convert("RGB"))
        h, w = img.shape[:2]
        cap = (h // 2 // 8) * (w // 2 // 8)
        if cap < N_BITS:
            print(f"{p.name:<20} {f'{h}x{w}':>11}   too small (holds {cap} bits)")
            continue

        bits = rng.integers(0, 2, N_BITS).astype(np.uint8)
        wm = sub.encode(img, bits)
        clean = (sub.decode(wm) == bits).mean()
        jp = (sub.decode(jpeg(wm, 75)) == bits).mean()
        pv = psnr(img, wm)

        clean_accs.append(clean); psnrs.append(pv); jpeg_accs.append(jp)
        flag = "" if clean == 1.0 else "  <- clean miss"
        print(f"{p.name:<20} {f'{h}x{w}':>11} {clean:>6.1%} {pv:>6.1f} {jp:>6.1%}{flag}")

    if clean_accs:
        print("-" * 56)
        print(f"{'mean':<20} {'':>11} {np.mean(clean_accs):>6.1%} "
              f"{np.mean(psnrs):>6.1f} {np.mean(jpeg_accs):>6.1%}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/samples")