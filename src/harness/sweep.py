import numpy as np
from .metrics import bit_accuracy, psnr, ssim

BLOCK = 8


def capacity_of(img, block=BLOCK):
    h, w = img.shape[:2]
    return (h // 2 // block) * (w // 2 // block)


def run_sweep(make_substrate, images, payload_sizes, attack=None, seed=0):
    rng = np.random.default_rng(seed)
    records = []
    for size in payload_sizes:
        for name, img in images:
            if capacity_of(img) < size:
                continue
            sub = make_substrate(size)
            bits = rng.integers(0, 2, size).astype(np.uint8)
            wm = sub.encode(img, bits)
            test = wm if attack is None else attack(wm)
            records.append({
                "image": name,
                "payload_bits": size,
                "bit_accuracy": bit_accuracy(bits, sub.decode(test)),
                "psnr": psnr(img, wm),
                "ssim": ssim(img, wm),
            })
    return records