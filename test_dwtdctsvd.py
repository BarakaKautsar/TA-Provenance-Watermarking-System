import numpy as np
from scipy.ndimage import gaussian_filter

from provwm.adapters.base import Substrate
from provwm.adapters.dwtdctsvd import DWTDCTSVD

rng = np.random.default_rng(0)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)


def texture_img(size=512):
    base = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    return np.clip(gaussian_filter(base.astype(float), (3, 3, 0)), 0, 255).astype(np.uint8)


def main():
    try:
        Substrate()
        print("[FAIL] Substrate() was instantiable")
    except TypeError:
        print("[ok] ABC enforced: Substrate() rejected")

    img = texture_img()
    n_bits = 94
    sub = DWTDCTSVD(n_bits=n_bits)         
    bits = rng.integers(0, 2, n_bits).astype(np.uint8)

    wm = sub.encode(img, bits)
    rec = sub.decode(wm)
    acc = (rec == bits).mean()
    print(f"[{'ok' if acc == 1.0 else 'FAIL'}] clean bit accuracy = {acc:.1%}  "
          f"| PSNR = {psnr(img, wm):.1f} dB  | Q = {sub.Q:g}")


    try:
        tiny = texture_img(128)                      
        DWTDCTSVD(n_bits=94).encode(tiny, bits)
        print("[FAIL] oversized payload was not rejected")
    except AssertionError as e:
        print(f"[ok] capacity guard fired: {e}")


if __name__ == "__main__":
    main()