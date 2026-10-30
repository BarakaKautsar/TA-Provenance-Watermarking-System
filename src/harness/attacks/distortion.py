import io
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

ATTACK_LABELS = {"rotation": "Rotasi", "resizedcrop": "Resized crop", "erasing": "Penghapusan area",
            "brightness": "Kecerahan", "contrast": "Kontras", "blurring": "Gaussian blur",
            "noise": "Gaussian noise", "compression": "Kompresi JPEG", "geo": "Kombinasi geometrik", "photo": "Kombinasi fotometrik", "deg": "Kombinasi degradasi", "all": "Kombinasi seluruh distorsi"}

STRENGTH_RANGES = {
    "rotation":    (0, 45),      # degrees
    "resizedcrop": (1, 0.5),     # area scale kept
    "erasing":     (0, 0.25),    # area fraction erased
    "brightness":  (1, 2),       # enhance factor
    "contrast":    (1, 2),       # enhance factor
    "blurring":    (0, 20),      # GaussianBlur radius
    "noise":       (0, 0.1),     # std in [0,1] pixel space
    "compression": (90, 10),     # JPEG quality
}

GEOMETRIC = {"rotation", "resizedcrop"}


def _absolute(strength, dtype):
    assert 0.0 <= strength <= 1.0, "strength must be in [0, 1]"
    lo, hi = STRENGTH_RANGES[dtype]
    val = strength * (hi - lo) + lo
    return min(max(val, min(lo, hi)), max(lo, hi))


def make_attack(distortion_type, strength, seed=0):
    assert distortion_type in STRENGTH_RANGES, f"unknown attack: {distortion_type}"
    param = _absolute(strength, distortion_type)

    def attack(img):
        rng = np.random.default_rng(seed)
        pil = Image.fromarray(img)

        if distortion_type == "rotation":
            out = pil.rotate(param, resample=Image.BILINEAR, fillcolor=(0, 0, 0))

        elif distortion_type == "brightness":
            out = ImageEnhance.Brightness(pil).enhance(param)

        elif distortion_type == "contrast":
            out = ImageEnhance.Contrast(pil).enhance(param)

        elif distortion_type == "blurring":
            out = pil.filter(ImageFilter.GaussianBlur(param))

        elif distortion_type == "compression":
            buf = io.BytesIO()
            pil.save(buf, format="JPEG", quality=int(param))
            out = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")

        elif distortion_type == "noise":
            arr = img.astype(np.float64) / 255.0
            arr = np.clip(arr + rng.normal(0, param, arr.shape), 0, 1)
            out = Image.fromarray((arr * 255).astype(np.uint8))

        elif distortion_type == "resizedcrop":
            # keep `param` of the AREA, random location, then resize back
            h, w = img.shape[:2]
            ch, cw = int(round(h*np.sqrt(param))), int(round(w*np.sqrt(param)))
            top = int(rng.integers(0, h-ch+1)); left = int(rng.integers(0, w-cw+1))
            crop = pil.crop((left, top, left+cw, top+ch)).resize((w, h), Image.BILINEAR)
            out = crop

        elif distortion_type == "erasing":
            # erase a random `param`-area rectangle (set to 0)
            arr = img.copy()
            h, w = arr.shape[:2]
            eh, ew = int(round(h*np.sqrt(param))), int(round(w*np.sqrt(param)))
            if eh > 0 and ew > 0:
                top = int(rng.integers(0, h-eh+1)); left = int(rng.integers(0, w-ew+1))
                arr[top:top+eh, left:left+ew] = 0
            out = Image.fromarray(arr)

        else:
            raise ValueError(distortion_type)

        return np.array(out.convert("RGB"))

    return attack

COMBINED = {
    "geo":   ["rotation", "resizedcrop", "erasing"],
    "photo": ["brightness", "contrast"],
    "deg":   ["blurring", "noise", "compression"],
    "all":   list(STRENGTH_RANGES),
}


def make_combined_attack(group, strength, seed=0):
    """WAVES DistCom: every component at the same relative strength, applied in list order."""
    steps = [make_attack(atk, strength, seed=seed + j) for j, atk in enumerate(COMBINED[group])]

    def attack(img):
        for step in steps:
            img = step(img)
        return img

    return attack