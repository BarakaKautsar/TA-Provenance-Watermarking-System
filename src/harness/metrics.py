from __future__ import annotations
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def bit_accuracy(original: np.ndarray, recovered: np.ndarray) -> float:
    original = np.asarray(original).ravel()
    recovered = np.asarray(recovered).ravel()
    if original.size != recovered.size:
        raise ValueError(f"bit length mismatch: {original.size} vs {recovered.size}")
    return float(np.mean(original == recovered))


def psnr(reference: np.ndarray, test: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(reference, test, data_range=255))


def ssim(reference: np.ndarray, test: np.ndarray) -> float:
    return float(structural_similarity(reference, test, channel_axis=-1, data_range=255))