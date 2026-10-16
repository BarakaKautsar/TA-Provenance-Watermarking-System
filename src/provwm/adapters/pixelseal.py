import os
import shutil
import sys

import numpy as np
from PIL import Image
import torch
import contextlib

from .base import Substrate

# reference: https://github.com/facebookresearch/videoseal 

@contextlib.contextmanager
def _pushd(path: str | None):
    if path is None:
        yield
        return
    prev = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)

class PixelSealSubstrate(Substrate):

    NBITS = 256
    IMG_SIZE_PROC = 256

    def __init__(self, card: str = "pixelseal", n_bits: int = NBITS,
                 device: str | None = None, repo_path: str | None = None,
                 ckpt_path: str | None = None,
                 scaling_w: float | None = None):
        if n_bits > self.NBITS:
            raise ValueError(
                f"n_bits={n_bits} exceeds PixelSeal's fixed {self.NBITS}-bit "
                f"channel; capacity cannot be raised without retraining."
            )
        self.n_bits = int(n_bits)


        if repo_path is not None and repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        import videoseal

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        if ckpt_path is not None:
            ckpt_path = os.path.abspath(ckpt_path)   # resolve before any chdir
            if not os.path.isfile(ckpt_path):
                raise FileNotFoundError(f"ckpt_path does not exist: {ckpt_path}")
            size = os.path.getsize(ckpt_path)
            if size < 1_000_000:
                raise RuntimeError(
                    f"{ckpt_path} is only {size} bytes -- likely a truncated "
                    f"download or an unfetched pointer, not a real checkpoint."
                )
            
        with _pushd(repo_path):
            if ckpt_path is not None:
                os.makedirs("ckpts", exist_ok=True)
                cached = os.path.join("ckpts", f"{card}_checkpoint.pth")
                if not os.path.exists(cached):
                    try:
                        os.symlink(ckpt_path, cached)
                    except OSError:
                        shutil.copyfile(ckpt_path, cached)
            self.model = videoseal.load(card).to(self.device).eval()
        
        if scaling_w is not None:
            self.model.blender.scaling_w = float(scaling_w)
        self.scaling_w = float(self.model.blender.scaling_w)

    def encode(self, image: np.ndarray, bits: np.ndarray) -> np.ndarray:
        bits = np.asarray(bits, dtype=np.uint8).ravel()
        assert bits.size == self.n_bits, \
            f"expected {self.n_bits} bits, got {bits.size}"
        msgs = self._to_msg(bits)
        x = self._to_tensor(image)
        with torch.no_grad():
            out = self.model.embed(x, msgs=msgs, is_video=False)
        return self._to_uint8(out["imgs_w"])

    def decode(self, image: np.ndarray) -> np.ndarray:
        x = self._to_tensor(image)
        with torch.no_grad():
            preds = self.model.detect(x, is_video=False)["preds"]
            bits = preds[0, 1:] > 0
        full = bits.cpu().numpy().astype(np.uint8)
        return full[: self.n_bits]

    def _to_msg(self, bits: np.ndarray) -> torch.Tensor:
        padded = np.zeros(self.NBITS, dtype=np.float32)
        padded[: bits.size] = bits
        return torch.from_numpy(padded).unsqueeze(0).to(self.device)  

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        pil = Image.fromarray(image).convert("RGB")
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def _to_uint8(self, tensor: torch.Tensor) -> np.ndarray:
        arr = tensor.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        return (arr * 255.0).round().astype(np.uint8)

    def roundtrip_check(self, image: np.ndarray, seed: int = 0) -> float:
        rng = np.random.default_rng(seed)
        bits = rng.integers(0, 2, size=self.n_bits, dtype=np.uint8)
        recovered = self.decode(self.encode(image, bits))
        return float((recovered == bits).mean())
    
    def decode_soft(self, image: np.ndarray) -> np.ndarray:
        x = self._to_tensor(image)
        with torch.no_grad():
            preds = self.model.detect(x, is_video=False)["preds"]
        return preds[0, 1:].cpu().numpy()[: self.n_bits]